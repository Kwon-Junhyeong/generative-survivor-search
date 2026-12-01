"""BNO08x (BNO085) over I2C with the SHTP / SH-2 protocol, the part the robot needs: game rotation vector,
calibrated gyroscope and accelerometer. Pure Python on smbus2; no interrupt or reset line (four wires: 3.3 V, GND,
SDA, SCL).

Packet: 4-byte header (length LSB, length MSB with the continuation bit, channel, sequence) + payload. Channels:
0 command, 1 executable, 2 sensor hub control, 3 input reports. A read of 4 bytes returns the header of the pending
packet; a second read of `length` bytes returns the whole packet (the device sends it again from the start).
Values are fixed point: quaternion Q14, gyroscope Q9 (rad/s), accelerometer Q8 (m/s^2).

Checked on the robot: GY-BNO08X board at address 0x4B on the Jetson's bus 7 (header pins 3 and 5),
product ID part 10004148, software 3.2.13.
"""
import struct
import time

from smbus2 import SMBus, i2c_msg

CH_EXECUTABLE, CH_CONTROL, CH_REPORTS = 1, 2, 3
ACCELEROMETER, GYROSCOPE, ROTATION_VECTOR, GAME_ROTATION_VECTOR = 0x01, 0x02, 0x05, 0x08
_PRODUCT_ID_REQUEST, _PRODUCT_ID_RESPONSE, _SET_FEATURE = 0xF9, 0xF8, 0xFD
# input report lengths (bytes, report ID included); 0xFB / 0xFA are the time base and its rebase
_LEN = {0xFB: 5, 0xFA: 5, 0x01: 10, 0x02: 10, 0x03: 10, 0x04: 10, 0x05: 14, 0x06: 10, 0x08: 12, 0x09: 14}


def parse_reports(payload):
    """Input-report payload (channel 3) -> list of (report id, values): quaternion (w, x, y, z) for the rotation
    vectors, (x, y, z) for the gyroscope (rad/s) and the accelerometer (m/s^2). Unknown reports end the parse."""
    out, i = [], 0
    while i < len(payload) and payload[i] in _LEN and i + _LEN[payload[i]] <= len(payload):
        rid = payload[i]
        r = payload[i:i + _LEN[rid]]
        if rid in (ROTATION_VECTOR, GAME_ROTATION_VECTOR):
            qi, qj, qk, qr = (v / 16384.0 for v in struct.unpack("<hhhh", r[4:12]))
            out.append((rid, (qr, qi, qj, qk)))
        elif rid == GYROSCOPE:
            out.append((rid, tuple(v / 512.0 for v in struct.unpack("<hhh", r[4:10]))))
        elif rid == ACCELEROMETER:
            out.append((rid, tuple(v / 256.0 for v in struct.unpack("<hhh", r[4:10]))))
        i += _LEN[rid]
    return out


class BNO08x:
    """One BNO08x on an I2C bus. Methods raise OSError on bus errors; the caller retries."""

    def __init__(self, bus=7, address=0x4B):
        self.bus_no, self.address = bus, address
        self.bus = SMBus(bus)
        self.seq = [0] * 6                 # SHTP sequence number per channel
        self.features = {}                 # report id -> interval (us), sent again after a sensor reset

    def close(self):
        self.bus.close()

    def read_packet(self):
        """(channel, payload) of the pending packet, or None when there is none."""
        h = i2c_msg.read(self.address, 4)
        self.bus.i2c_rdwr(h)
        h = bytes(h)
        n = (h[0] | h[1] << 8) & 0x7FFF
        if n < 4 or n == 0x7FFF:
            return None
        m = i2c_msg.read(self.address, n)
        self.bus.i2c_rdwr(m)
        d = bytes(m)
        return d[2], d[4:n]

    def send(self, channel, payload):
        """Write one SHTP packet (header + payload) on `channel` and advance that channel's sequence number."""
        n = len(payload) + 4
        self.bus.i2c_rdwr(i2c_msg.write(self.address, [n & 0xFF, n >> 8, channel, self.seq[channel]] + list(payload)))
        self.seq[channel] = (self.seq[channel] + 1) & 0xFF

    def drain(self, limit=30):
        """Read the packets left from a power-up or reset (advertisement, reset complete); returns their number."""
        n = 0
        for _ in range(limit):
            if self.read_packet() is None:
                break
            n += 1
            time.sleep(0.003)
        return n

    def product_id(self, timeout=1.0):
        """dict(reset_cause, version, part, build) or None. reset_cause: 1 power-on, 2 internal, 3 watchdog,
        4 external, 5 other."""
        self.send(CH_CONTROL, [_PRODUCT_ID_REQUEST, 0])
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            p = self.read_packet()
            if p and p[0] == CH_CONTROL and p[1] and p[1][0] == _PRODUCT_ID_RESPONSE:
                d = p[1]
                part, build = struct.unpack("<II", d[4:12])
                return dict(reset_cause=d[1], version="%d.%d.%d" % (d[2], d[3], struct.unpack("<H", d[12:14])[0]),
                            part=part, build=build)
            time.sleep(0.005)
        return None

    def enable(self, report, rate_hz):
        """Ask for a report at rate_hz (0 = off). The sensor picks the nearest rate it supports."""
        us = 0 if rate_hz <= 0 else int(round(1e6 / rate_hz))
        self.features[report] = us
        self._set_feature(report, us)

    def _set_feature(self, report, us):
        """Set Feature command (0xFD) for `report` with a report interval of `us` microseconds, other fields 0."""
        self.send(CH_CONTROL, [_SET_FEATURE, report, 0, 0, 0] + list(struct.pack("<I", us)) + [0] * 8)

    def restore(self):
        """Send every requested feature again (after the sensor restarted)."""
        self.seq = [0] * 6
        for report, us in self.features.items():
            self._set_feature(report, us)
            time.sleep(0.005)

    def poll(self):
        """Reports of the pending packet: list of (report id, values); [] when there is none. A 'reset complete'
        on the executable channel gives [("reset", None)]."""
        p = self.read_packet()
        if p is None:
            return []
        ch, d = p
        if ch == CH_REPORTS:
            return parse_reports(d)
        if ch == CH_EXECUTABLE and d and d[0] == 1:
            return [("reset", None)]
        return []
