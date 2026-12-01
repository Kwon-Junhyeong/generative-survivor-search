// Arduino Nano drive firmware: two DC motors with quadrature encoders, a PI speed loop per wheel, and a line
// protocol over USB serial (115200 baud) to the Jetson, where nlos_base (ros2_control) is the other end.
//
//   Jetson -> Nano : "v <left> <right>\n"      wheel speed targets in encoder counts/s, integers, |x| <= MAX_TARGET.
//                                               'V' is accepted too. Malformed or out-of-range lines are ignored.
//                                               A target of 0 stops that wheel at once (PWM 0). With no valid line
//                                               for COMMAND_TIMEOUT_MS both wheels stop.
//   Nano -> Jetson : "e <left> <right> <ms>\n"  every SAMPLE_MS: cumulative encoder counts (signed 32-bit, wrapping)
//                                               and the Nano's millis(); skipped when the TX buffer is full.
//                    "# READY NANO JETSON DRIVE v1" once at boot.
// One encoder count = one rising edge of channel A.
#include <Arduino.h>
#include <stdint.h>
#include <stdio.h>

// Wheel mapping for the robot with the large wheels at the front: the left wheel is on channel 2.
// Verify the channel, direction and encoder sign on the assembled robot before driving.
constexpr uint8_t LEFT_CHANNEL = 2;
constexpr uint8_t LEFT_FORWARD_DIR = LOW;      // DIR pin level that turns the wheel forward
constexpr uint8_t RIGHT_FORWARD_DIR = HIGH;
constexpr bool LEFT_B_HIGH_IS_FORWARD = true;  // encoder B level at a rising A edge when turning forward
constexpr bool RIGHT_B_HIGH_IS_FORWARD = false;

constexpr uint16_t SAMPLE_MS = 20;             // control and encoder report period (ms)
constexpr uint16_t COMMAND_TIMEOUT_MS = 300;   // stop both wheels when no valid command arrives for this long
constexpr uint16_t REVERSE_PAUSE_MS = 40;      // PWM off for this long before the DIR pin is flipped
constexpr int16_t MAX_TARGET = 1800;  // Encoder counts per second.
constexpr uint8_t MAX_PWM = 150;     // Initial bench-test limit.
constexpr float KP = 0.14f;          // PWM steps per (count/s) of speed error
constexpr float KI = 0.60f;
constexpr float KD = 0.0f;           // Start with PI until the encoder noise is measured.
constexpr float SPEED_FILTER_SECONDS = 0.060f;  // time constant of the low-pass filter on the measured speed

// Motor driver and encoder pins of one channel. Encoder A must be an interrupt pin (2 or 3 on the Nano).
struct ChannelPins {
  uint8_t dir;
  uint8_t pwm;
  uint8_t a;
  uint8_t b;
};

constexpr ChannelPins MOTOR1 = {8, 9, 2, 4};
constexpr ChannelPins MOTOR2 = {7, 10, 3, 5};
static_assert(LEFT_CHANNEL == 1 || LEFT_CHANNEL == 2, "LEFT_CHANNEL must be 1 or 2");

struct Wheel {
  const ChannelPins pins;
  const uint8_t forwardDir;
  const bool bHighIsForward;
  // Unsigned arithmetic wraps explicitly. The wire format is signed 32-bit.
  volatile uint32_t count = 0;     // encoder counts, updated in the interrupt
  uint32_t previousCount = 0;      // count at the previous control step
  int16_t target = 0;              // counts/s, signed (positive = forward)
  int8_t driveSign = 1;            // direction currently set on the DIR pin
  bool reversing = false;          // in the REVERSE_PAUSE_MS pause before a direction change
  uint32_t reverseStartedAt = 0;
  float speed = 0.0f;              // filtered measured speed, counts/s
  float integral = 0.0f;           // integral term in PWM steps, kept within 0..MAX_PWM

  Wheel(ChannelPins channel, uint8_t direction, bool bHigh)
    : pins(channel), forwardDir(direction), bHighIsForward(bHigh) {}
};

// Explicit declarations keep Arduino's sketch preprocessor from inferring
// declarations that reference Wheel before its definition.
void countEdge(Wheel &wheel);
void stopWheel(Wheel &wheel);
void updateWheel(Wheel &wheel, uint32_t count, uint32_t now, float seconds);
void setupWheel(Wheel &wheel, void (*onEdge)());

Wheel left(LEFT_CHANNEL == 1 ? MOTOR1 : MOTOR2, LEFT_FORWARD_DIR, LEFT_B_HIGH_IS_FORWARD);
Wheel right(LEFT_CHANNEL == 1 ? MOTOR2 : MOTOR1, RIGHT_FORWARD_DIR, RIGHT_B_HIGH_IS_FORWARD);

uint32_t lastSampleAt = 0;
uint32_t lastCommandAt = 0;
bool commandFresh = false;      // a valid command arrived and the timeout has not stopped the wheels since
char commandLine[32];
uint8_t commandLength = 0;
bool discardLine = false;       // the current line is too long or has a bad character: drop it up to '\n'

// Interrupt on a rising edge of encoder A: B gives the direction.
void countEdge(Wheel &wheel) {
  const bool bHigh = digitalRead(wheel.pins.b) == HIGH;
  if (bHigh == wheel.bHighIsForward) {
    ++wheel.count;
  } else {
    --wheel.count;
  }
}

void leftEdge() { countEdge(left); }
void rightEdge() { countEdge(right); }

// Two's-complement reading of a wrapped counter (or of a difference of two counters).
int32_t signedCount(uint32_t bits) {
  if (bits <= INT32_MAX) {
    return static_cast<int32_t>(bits);
  }
  return -1 - static_cast<int32_t>(UINT32_MAX - bits);
}

void stopWheel(Wheel &wheel) {
  analogWrite(wheel.pins.pwm, 0);
  wheel.target = 0;
  wheel.integral = 0.0f;
  wheel.reversing = false;
}

void stopIfStale(uint32_t now) {
  if (commandFresh && uint32_t(now - lastCommandAt) >= COMMAND_TIMEOUT_MS) {
    stopWheel(left);
    stopWheel(right);
    commandFresh = false;
  }
}

void skipSpaces(const char *&text) {
  while (*text == ' ' || *text == '\t') {
    ++text;
  }
}

// Parses " <signed integer>" (at least one blank first) and advances `text`. False if |value| > MAX_TARGET.
bool readTarget(const char *&text, int16_t &target) {
  if (*text != ' ' && *text != '\t') {
    return false;
  }
  skipSpaces(text);
  const bool negative = *text == '-';
  if (negative || *text == '+') {
    ++text;
  }
  if (*text < '0' || *text > '9') {
    return false;
  }
  int16_t magnitude = 0;
  do {
    magnitude = magnitude * 10 + (*text++ - '0');
    if (magnitude > MAX_TARGET) {
      return false;
    }
  } while (*text >= '0' && *text <= '9');
  target = negative ? -magnitude : magnitude;
  return true;
}

// Applies one complete line "v <left> <right>"; any other line is ignored and does not reset the timeout.
void acceptCommand(const char *text) {
  if (*text != 'v' && *text != 'V') {
    return;
  }
  ++text;
  int16_t leftTarget;
  int16_t rightTarget;
  if (!readTarget(text, leftTarget) || !readTarget(text, rightTarget)) {
    return;
  }
  skipSpaces(text);
  if (*text != '\0') {
    return;
  }

  lastCommandAt = millis();
  commandFresh = true;
  left.target = leftTarget;
  right.target = rightTarget;
  if (leftTarget == 0) {
    stopWheel(left);
  }
  if (rightTarget == 0) {
    stopWheel(right);
  }
}

// Reads at most 32 bytes per call and assembles lines; a trailing '\r' is dropped. Lines longer than 31
// characters or with non-printable characters are discarded whole.
void readSerialCommands() {
  for (uint8_t i = 0; i < 32 && Serial.available() > 0; ++i) {
    const char next = static_cast<char>(Serial.read());
    if (next == '\n') {
      if (!discardLine) {
        if (commandLength > 0 && commandLine[commandLength - 1] == '\r') {
          --commandLength;
        }
        commandLine[commandLength] = '\0';
        acceptCommand(commandLine);
      }
      commandLength = 0;
      discardLine = false;
    } else if (!discardLine) {
      if (commandLength == sizeof(commandLine) - 1 ||
          ((next < ' ' || next > '~') && next != '\t' && next != '\r')) {
        discardLine = true;
      } else {
        commandLine[commandLength++] = next;
      }
    }
  }
}

// Clamps a PWM magnitude to 0..MAX_PWM (the direction is set by the DIR pin, not by the sign).
float boundOutput(float value) {
  if (value < 0.0f) {
    return 0.0f;
  }
  return value > MAX_PWM ? MAX_PWM : value;
}

// One control step: filter the measured speed, handle a direction change (PWM off, pause, flip DIR), then
// PI(D) on the speed magnitude in the commanded direction. `seconds` is the time since the previous step.
void updateWheel(Wheel &wheel, uint32_t count, uint32_t now, float seconds) {
  const float rawSpeed = signedCount(count - wheel.previousCount) / seconds;
  wheel.previousCount = count;
  const float oldSpeed = wheel.speed;
  wheel.speed += (rawSpeed - oldSpeed) * (seconds / (SPEED_FILTER_SECONDS + seconds));

  if (wheel.target == 0) {
    return;
  }
  const int8_t wantedSign = wheel.target > 0 ? 1 : -1;
  if (wantedSign != wheel.driveSign) {
    if (!wheel.reversing) {
      analogWrite(wheel.pins.pwm, 0);
      wheel.integral = 0.0f;
      wheel.reverseStartedAt = now;
      wheel.reversing = true;
      return;
    }
    if (uint32_t(now - wheel.reverseStartedAt) < REVERSE_PAUSE_MS) {
      return;
    }
    wheel.driveSign = wantedSign;
    digitalWrite(wheel.pins.dir, wantedSign > 0 ? wheel.forwardDir : !wheel.forwardDir);
  }
  wheel.reversing = false;

  const float error = (wheel.target - wheel.speed) * wantedSign;
  const float pd = KP * error - KD * (wheel.speed - oldSpeed) * wantedSign / seconds;
  const float nextIntegral = boundOutput(wheel.integral + KI * error * seconds);
  const float candidate = pd + nextIntegral;
  // Allow the integral to unwind when saturated, but do not build it further.
  if (!((candidate > MAX_PWM && error > 0.0f) || (candidate < 0.0f && error < 0.0f))) {
    wheel.integral = nextIntegral;
  }
  analogWrite(wheel.pins.pwm, static_cast<uint8_t>(boundOutput(pd + wheel.integral) + 0.5f));
}

// Sends "e <left> <right> <ms>\n"; never blocks: the line is dropped if the TX buffer lacks room.
void sendEncoderSample(uint32_t leftCount, uint32_t rightCount, uint32_t now) {
  char line[48];
  const int size = snprintf(line, sizeof(line), "e %ld %ld %lu\n",
      static_cast<long>(signedCount(leftCount)), static_cast<long>(signedCount(rightCount)),
      static_cast<unsigned long>(now));
  if (size > 0 && size < static_cast<int>(sizeof(line)) && Serial.availableForWrite() >= size) {
    Serial.write(reinterpret_cast<const uint8_t *>(line), size);
  }
}

void setupWheel(Wheel &wheel, void (*onEdge)()) {
  digitalWrite(wheel.pins.pwm, LOW);
  pinMode(wheel.pins.pwm, OUTPUT);
  stopWheel(wheel);
  digitalWrite(wheel.pins.dir, wheel.forwardDir);
  pinMode(wheel.pins.dir, OUTPUT);
  pinMode(wheel.pins.a, INPUT_PULLUP);
  pinMode(wheel.pins.b, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(wheel.pins.a), onEdge, RISING);
}

void setup() {
  setupWheel(left, leftEdge);
  setupWheel(right, rightEdge);
  Serial.begin(115200);
  Serial.println(F("# READY NANO JETSON DRIVE v1"));
  lastSampleAt = millis();
}

void loop() {
  stopIfStale(millis());
  readSerialCommands();
  const uint32_t now = millis();
  const uint32_t elapsed = now - lastSampleAt;
  if (elapsed < SAMPLE_MS) {
    return;
  }
  lastSampleAt = now;

  // The Nano is 8-bit, so copy both 32-bit counters with interrupts paused.
  noInterrupts();
  const uint32_t leftCount = left.count;
  const uint32_t rightCount = right.count;
  interrupts();

  const float seconds = elapsed * 0.001f;
  updateWheel(left, leftCount, now, seconds);
  updateWheel(right, rightCount, now, seconds);
  sendEncoderSample(leftCount, rightCount, now);
}
