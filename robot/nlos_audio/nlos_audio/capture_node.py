"""Microphone capture of the ReSpeaker XVF3800 (no direction estimate: that is the acoustic model's job).

Capture: `arecord` on the 6-channel firmware (hw:Array,0, 16 kHz, S16_LE); channels 2-5 are the raw microphones.
Their positions in the `mic_array` frame (x forward, y left) are in nlos_bringup/urdf/nlos.urdf.xacro.

Published:
  /audio/raw       std_msgs/Int16MultiArray    the captured samples as they come from the device, for the acoustic
                   model and for recording (ros2 bag): blocks of 50 ms, all `channels` interleaved (dim 0 = samples,
                   dim 1 = channels; the raw microphones are the channels `mic_channels`), layout.data_offset = index
                   of the block's first sample since the node started (modulo 2^32), so a lost block shows as a gap
  /audio/level_db  std_msgs/Float32            level of the last `window` seconds of the raw microphones (dB re 1 LSB rms)
  /audio/mic_db    std_msgs/Float32MultiArray  level of each raw microphone over the last 100 ms, in the order of
                   mic_channels
  /audio/active    std_msgs/Bool               level above the running noise floor by `active_db`
/audio/raw is published as each 50 ms block is read; the three level topics every `update` seconds.

    ros2 run nlos_audio capture        (started by nlos_bringup/launch/console.launch.py)

Parameters: device (hw:Array,0), rate (16000 Hz), channels (6), mic_channels ([4, 5, 2, 3]: front-left,
front-right, rear-right, rear-left per the URDF), window (0.5 s), active_db (8.0 dB), update (0.25 s).
"""
import array
import math
import subprocess
import threading

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, Float32, Float32MultiArray, Int16MultiArray, MultiArrayDimension


class Capture(Node):
    def __init__(self):
        super().__init__("audio_capture")
        self.device = self.declare_parameter("device", "hw:Array,0").value
        self.fs = int(self.declare_parameter("rate", 16000).value)
        self.n_ch = int(self.declare_parameter("channels", 6).value)
        self.mic_ch = list(self.declare_parameter("mic_channels", [4, 5, 2, 3]).value)
        self.window = float(self.declare_parameter("window", 0.5).value)
        self.active_db = float(self.declare_parameter("active_db", 8.0).value)
        update = float(self.declare_parameter("update", 0.25).value)
        self.pub_raw = self.create_publisher(Int16MultiArray, "/audio/raw", 100)
        self.pub_lvl = self.create_publisher(Float32, "/audio/level_db", 10)
        self.pub_mic = self.create_publisher(Float32MultiArray, "/audio/mic_db", 10)
        self.pub_act = self.create_publisher(Bool, "/audio/active", 10)
        self.buf = np.zeros((int(self.window * self.fs), len(self.mic_ch)), np.float32)
        self.lock = threading.Lock()
        self.floor_db = None
        self.got = 0
        self.n_read = 0                         # samples read from the device so far
        self.proc = subprocess.Popen(
            ["arecord", "-q", "-D", self.device, "-f", "S16_LE", "-r", str(self.fs), "-c", str(self.n_ch), "-t", "raw"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        threading.Thread(target=self.reader, daemon=True).start()
        self.create_timer(update, self.process)
        self.get_logger().info("capture on %s, raw microphones %s" % (self.device, self.mic_ch))

    def reader(self):
        """Thread: read 50 ms blocks from arecord, publish each on /audio/raw, keep the last `window` s of the
        raw microphones in self.buf."""
        chunk = int(0.05 * self.fs) * self.n_ch * 2
        while rclpy.ok():
            data = self.proc.stdout.read(chunk)
            if not data:
                self.get_logger().error("arecord stopped")
                return
            n = len(data) // (2 * self.n_ch)
            msg = Int16MultiArray()
            msg.layout.dim = [MultiArrayDimension(label="samples", size=n, stride=n * self.n_ch),
                              MultiArrayDimension(label="channels", size=self.n_ch, stride=self.n_ch)]
            msg.layout.data_offset = self.n_read % 2 ** 32
            msg.data = array.array("h", data[:n * 2 * self.n_ch])
            self.pub_raw.publish(msg)
            self.n_read += n
            x = np.frombuffer(data[:n * 2 * self.n_ch], np.int16).reshape(-1, self.n_ch)[:, self.mic_ch].astype(np.float32)
            with self.lock:
                k = len(x)
                self.buf = np.roll(self.buf, -k, axis=0)
                self.buf[-k:] = x
                self.got += k

    def process(self):
        """Timer: levels of the buffered window (mean removed per microphone), noise floor and activity flag.
        Publishes nothing until the first `window` seconds have been read."""
        with self.lock:
            if self.got < len(self.buf):
                return
            seg = self.buf.copy()
        seg -= seg.mean(0)
        level = 10 * math.log10(float((seg ** 2).mean()) + 1e-9)
        if self.floor_db is None:               # noise floor: follows quiet levels quickly, loud ones slowly
            self.floor_db = level
        else:
            self.floor_db += (0.2 if level < self.floor_db else 0.005) * (level - self.floor_db)
        self.pub_lvl.publish(Float32(data=level))
        mic = 10 * np.log10((seg[-int(0.1 * self.fs):] ** 2).mean(0) + 1e-9)
        self.pub_mic.publish(Float32MultiArray(data=[float(v) for v in mic]))
        self.pub_act.publish(Bool(data=bool(level > self.floor_db + self.active_db)))

    def destroy_node(self):
        self.proc.terminate()
        super().destroy_node()


def main():
    rclpy.init()
    node = Capture()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
