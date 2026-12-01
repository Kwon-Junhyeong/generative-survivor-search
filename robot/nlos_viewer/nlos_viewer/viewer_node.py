"""Web console of the NLOS robot (ROS 2 node `nlos_console`), served by the robot itself: no app, no internet.

    ros2 run nlos_viewer viewer [--ros-args -p port:=8080]      (nlos_bringup/console.launch.py starts it too)

Open http://<robot IP>:8080 for the operator console (web/index.html) or /show for the read-only presentation screen
(web/show.html). The node reads /map, /scan, /odom, /joint_states, /imu/data, /acoustic/pose, /acoustic/spectrum,
/audio/mic_db, /audio/active, the camera, /cmd_vel_nav, /plan, /search/state (JSON) and TF; it publishes /cmd_vel,
/search/method and /camera/image_jpeg, calls /search/start, /search/stop, /rtabmap/reset and Nav2 /navigate_to_pose,
and starts / stops the launch files of PROCS. The HTTP endpoints are listed in make_handler.
Besides ROS 2 it needs numpy and PyYAML; OpenCV is optional (without it the camera view is off).
"""
import collections
import glob
import json
import math
import os
import socket
import struct
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from nav_msgs.msg import Path as NavPath
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image, Imu, JointState, LaserScan
from std_msgs.msg import Bool, Float32, Float32MultiArray, String
from tf2_ros import Buffer, TransformListener

try:
    import cv2
except ImportError:                       # camera view disabled, everything else works
    cv2 = None

WEB_FILES = {"/": ("index.html", "text/html; charset=utf-8"),
             "/index.html": ("index.html", "text/html; charset=utf-8"),
             "/style.css": ("style.css", "text/css; charset=utf-8"),
             "/app.js": ("app.js", "application/javascript; charset=utf-8"),
             "/view3d.js": ("view3d.js", "application/javascript; charset=utf-8"),
             "/icons.js": ("icons.js", "application/javascript; charset=utf-8"),
             "/demo.js": ("demo.js", "application/javascript; charset=utf-8"),
             "/pipeline.js": ("pipeline.js", "application/javascript; charset=utf-8"),
             "/state.js": ("state.js", "application/javascript; charset=utf-8"),
             "/show": ("show.html", "text/html; charset=utf-8"),
             "/show.css": ("show.css", "text/css; charset=utf-8"),
             "/show.js": ("show.js", "application/javascript; charset=utf-8"),
             "/vendor/three.module.min.js": ("vendor/three.module.min.js", "application/javascript; charset=utf-8"),
             "/vendor/OrbitControls.js": ("vendor/OrbitControls.js", "application/javascript; charset=utf-8"),
             "/vendor/STLLoader.js": ("vendor/STLLoader.js", "application/javascript; charset=utf-8"),
             # Pretendard (SIL OFL), subset to KS X 1001 Hangul + Latin: the same typeface on every device
             "/vendor/pretendard-400.woff2": ("vendor/pretendard-400.woff2", "font/woff2"),
             "/vendor/pretendard-500.woff2": ("vendor/pretendard-500.woff2", "font/woff2"),
             "/vendor/pretendard-600.woff2": ("vendor/pretendard-600.woff2", "font/woff2")}
MESH_PART = 196608                          # bytes per mesh piece (192 KiB), see /meshes/ in make_handler
# TF frames shown in the 3D view (relative to base_link)
FRAMES = ["laser", "mic_array", "camera_link", "imu_link", "left_wheel", "right_wheel"]
# display meshes of the URDF (nlos_bringup/meshes, mm): name, link, color (same as nlos.urdf.xacro)
MESHES = [("chassis", "base_link", "#ebebe3"), ("caster_wheels", "base_link", "#383838"),
          ("motors", "base_link", "#bfb085"), ("power", "base_link", "#45454d"), ("boards", "base_link", "#1f7845"),
          ("jetson", "base_link", "#2e2e33"), ("lidar", "base_link", "#141414"), ("mic_array", "base_link", "#0f0f0f"),
          ("camera", "base_link", "#1f804f"), ("imu", "base_link", "#784fb5"),
          ("wheel_left", "left_wheel", "#1a1a1a"), ("wheel_right", "right_wheel", "#1a1a1a")]


def yaw_of(q):
    """Yaw (rad, about z) of a geometry_msgs quaternion."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Rate:
    """Message rate over the last few seconds and time since the last message."""

    def __init__(self):
        self.t = collections.deque(maxlen=200)

    def tick(self):
        self.t.append(time.monotonic())

    def report(self):
        """{"hz": rate over the last 3 s, "age": s since the last message, or None if none came}."""
        now = time.monotonic()
        if not self.t:
            return {"hz": 0.0, "age": None}
        recent = [x for x in self.t if now - x < 3.0]
        hz = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 and recent[-1] > recent[0] else 0.0
        return {"hz": round(hz, 1), "age": round(now - self.t[-1], 2)}


class SystemStats:
    """Jetson load, memory, temperatures, input power and network, refreshed every second in a thread (`data`)."""

    def __init__(self):
        self.data = {}
        self.prev_cpu = None
        self.zones = {}
        for z in glob.glob("/sys/class/thermal/thermal_zone*"):
            try:
                self.zones[open(z + "/type").read().strip().replace("-thermal", "")] = z + "/temp"
            except OSError:
                pass
        self.gpu_load = next(iter(glob.glob("/sys/devices/platform/bus@0/*.gpu/load")
                                  + glob.glob("/sys/devices/platform/*.gpu/load")
                                  + glob.glob("/sys/devices/gpu.0/load")), None)
        self.power = None                 # (voltage file, current file) of VDD_IN on the INA3221
        for hw in glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*"):
            for lab in glob.glob(hw + "/in*_label"):
                try:
                    if open(lab).read().strip() == "VDD_IN":
                        n = lab.split("/in")[-1].split("_")[0]
                        self.power = (hw + "/in%s_input" % n, hw + "/curr%s_input" % n)
                except OSError:
                    pass
        self.net_t = 0.0
        threading.Thread(target=self.loop, daemon=True).start()

    @staticmethod
    def _read(path, default=None):
        try:
            return open(path).read().strip()
        except OSError:
            return default

    def loop(self):
        self.net = {"host": socket.gethostname(), "ip": [], "ssid": None}
        while True:
            try:
                self.update()
            except Exception:
                pass
            time.sleep(1.0)

    def update(self):
        """CPU % (from /proc/stat deltas), memory GiB, temperatures deg C, GPU %, VDD_IN power W and voltage V,
        uptime s; the network (interfaces that are UP, Wi-Fi SSID) at most every 5 s."""
        if True:
            d = {}
            with open("/proc/stat") as f:
                v = [int(x) for x in f.readline().split()[1:]]
            idle, total = v[3] + v[4], sum(v)
            if self.prev_cpu:
                di, dt = idle - self.prev_cpu[0], total - self.prev_cpu[1]
                d["cpu"] = round(100.0 * (1 - di / dt), 1) if dt else 0.0
            self.prev_cpu = (idle, total)
            mem = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, val = line.split(":")
                    mem[k] = int(val.split()[0])
            d["mem_used"] = round((mem["MemTotal"] - mem["MemAvailable"]) / 1048576, 2)
            d["mem_total"] = round(mem["MemTotal"] / 1048576, 2)
            d["temp"] = {k: round(int(self._read(p, "0")) / 1000, 1) for k, p in self.zones.items()
                         if k in ("cpu", "gpu", "tj", "soc0")}
            if self.gpu_load:
                d["gpu"] = round(int(self._read(self.gpu_load, "0")) / 10, 1)
            if self.power:
                mv, ma = self._read(self.power[0]), self._read(self.power[1])
                if mv and ma:
                    d["power_w"] = round(int(mv) * int(ma) / 1e6, 2)
                    d["vin"] = round(int(mv) / 1000, 2)
            d["uptime"] = int(float(self._read("/proc/uptime", "0 0").split()[0]))
            if time.monotonic() - self.net_t > 5:
                self.net_t = time.monotonic()
                self.net = {"host": socket.gethostname(), "ip": [], "ssid": None}
                try:
                    out = subprocess.run(["ip", "-4", "-br", "addr"], capture_output=True, text=True, timeout=2).stdout
                    for line in out.splitlines():
                        p = line.split()
                        if len(p) >= 3 and p[1] == "UP" and not p[0].startswith(("docker", "l4tbr")):
                            self.net["ip"].append([p[0], p[2].split("/")[0]])
                    self.net["ssid"] = subprocess.run(["iwgetid", "-r"], capture_output=True, text=True,
                                                      timeout=2).stdout.strip() or None
                except Exception:
                    pass
            d["net"] = self.net
            self.data = d


# topics of the "record" process (ros2 bag record)
BAG_TOPICS = ["/tf", "/tf_static", "/odom", "/odom_wheel", "/imu/data", "/joint_states", "/scan", "/map", "/cmd_vel", "/cmd_vel_nav", "/plan",
              "/audio/raw", "/audio/mic_db", "/audio/level_db", "/audio/active", "/acoustic/spectrum", "/acoustic/spectrum_early",
              "/acoustic/pose", "/search/state", "/search/method", "/robot_description",
              "/camera/image_jpeg", "/camera/camera_info"]
# The camera goes into the bag as the JPEG frames the console shows (/camera/image_jpeg, at most 10 fps, about
# 0.3 MB/s); /camera/image_raw (bgr8, 640 x 480, 15 fps) would be about 14 MB/s.
# robot processes the console can start / stop: key -> (label on the page, command). The console runs as a service,
# so field use needs only a browser.
PROCS = {
    "robot": ("Drive · LiDAR · SLAM", ["ros2", "launch", "nlos_bringup", "robot.launch.py"]),
    "nav2": ("Nav2", ["ros2", "launch", "nlos_bringup", "nav2.launch.py"]),
    "search": ("Search node", ["ros2", "launch", "nlos_bringup", "search.launch.py"]),
    "record": ("Experiment recording (rosbag)", None),          # command built at start (output folder with the time)
}


class Procs:
    """Start / stop the PROCS commands as process groups. Each run logs to
    ~/Documents/nlos_ws/data/logs/<name>_<time>.log, bags go to ~/Documents/nlos_ws/data/bags/run_<time>.
    start / stop return (ok, message for the page)."""

    def __init__(self):
        self.p, self.t, self.info = {}, {}, {}
        self.log_dir = os.path.expanduser("~/Documents/nlos_ws/data/logs")
        os.makedirs(self.log_dir, exist_ok=True)

    def running(self, name):
        p = self.p.get(name)
        return p is not None and p.poll() is None

    def start(self, name):
        if name not in PROCS:
            return False, "Unknown item"
        if self.running(name):
            return True, "Already running"
        stamp = time.strftime("%Y%m%d_%H%M%S")
        cmd = PROCS[name][1]
        if name == "record":
            out = os.path.expanduser("~/Documents/nlos_ws/data/bags/run_" + stamp)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            cmd = ["ros2", "bag", "record", "-o", out] + BAG_TOPICS
            self.info[name] = out
        log = open(os.path.join(self.log_dir, "%s_%s.log" % (name, stamp)), "w")
        self.p[name] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        start_new_session=True)
        self.t[name] = time.time()
        return True, PROCS[name][0] + " started"

    def stop(self, name):
        p = self.p.get(name)
        if p is None or p.poll() is not None:
            return True, "Not running"
        import signal
        # SIGINT to the leader only: ros2 launch forwards it to its nodes (a group-wide SIGINT would interrupt
        # each node twice, mid-shutdown). Whatever is left of the group after 10 s is terminated, then killed.
        for sig, wait in ((signal.SIGINT, 10), (signal.SIGTERM, 4), (signal.SIGKILL, 2)):
            try:
                if sig == signal.SIGINT:
                    p.send_signal(sig)
                else:
                    os.killpg(p.pid, sig)
                p.wait(timeout=wait)
                break
            except Exception:
                pass
        try:
            os.killpg(p.pid, signal.SIGKILL)   # leftovers (a node that outlived its launch)
        except Exception:
            pass
        self.p.pop(name, None)          # stopped on purpose: show "Off", not an exit code
        return True, PROCS[name][0] + " stopped"

    def status(self):
        out = {}
        for k, (label, _) in PROCS.items():
            p = self.p.get(k)
            out[k] = {"label": label, "running": self.running(k),
                      "since": self.t.get(k) if self.running(k) else None,
                      "rc": None if p is None or p.poll() is None else p.returncode, "info": self.info.get(k)}
        return out

    def stop_all(self):
        for k in list(PROCS)[::-1]:
            self.stop(k)


class Console(Node):
    """The ROS side of the console: keeps the latest messages (under `lock`, read by the HTTP threads) and sends the
    commands the page asks for."""

    def __init__(self):
        super().__init__("nlos_console")
        self.port = self.declare_parameter("port", 8080).value
        self.max_lin = self.declare_parameter("max_linear", 0.25).value      # m/s
        self.max_ang = self.declare_parameter("max_angular", 1.5).value      # rad/s
        self.cmd_timeout = self.declare_parameter("cmd_timeout", 0.3).value  # s
        self.base_frame = self.declare_parameter("base_frame", "base_link").value
        self.map_dir = os.path.expanduser(self.declare_parameter("map_dir", "~/Documents/nlos_ws/data/maps").value)
        self.cam_topic = self.declare_parameter("camera_topic", "/camera/image_raw").value
        self.cam_width = int(self.declare_parameter("camera_width", 640).value)   # wider frames are scaled down
        self.jpeg_q = int(self.declare_parameter("jpeg_quality", 70).value)
        self.log_requests = bool(self.declare_parameter("log_requests", False).value)

        share = get_package_share_directory("nlos_bringup")
        with open(os.path.join(share, "config", "robot.yaml"), encoding="utf-8") as f:
            self.robot = yaml.safe_load(f)
        self.mesh_dir = os.path.join(share, "meshes")

        self.lock = threading.Lock()
        self.rates = {k: Rate() for k in ("scan", "odom", "joints", "map", "doa", "camera", "imu")}
        self.map_bytes, self.map_seq, self.map_info = None, 0, None
        self.scan = self.odom = self.joints = None
        self.doa = None
        self.doa_spec = self.mic_db = None
        self.doa_active = False
        self.cam_msg, self.cam_jpeg, self.cam_jpeg_stamp = None, None, None
        self.cmd, self.cmd_time, self.cmd_active = (0.0, 0.0), 0.0, False
        self.estop_until = 0.0                     # zero velocity is held until this time (emergency stop)
        self.sys = SystemStats()
        self.procs = Procs()

        self.tf = Buffer(cache_time=Duration(seconds=10.0))
        self.tf_listener = TransformListener(self.tf, self)
        map_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, map_qos)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(JointState, "/joint_states", self.on_joints, 10)
        self.create_subscription(Imu, "/imu/data", lambda msg: self.rates["imu"].tick(), 10)
        self.create_subscription(PoseStamped, "/acoustic/pose", self.on_doa, 10)
        self.create_subscription(Float32MultiArray, "/acoustic/spectrum", self.on_spec, 10)
        self.create_subscription(Float32MultiArray, "/audio/mic_db", self.on_mic, 10)
        self.create_subscription(Bool, "/audio/active", self.on_active, 10)
        self.create_subscription(Image, self.cam_topic, self.on_image, qos_profile_sensor_data)
        # camera for the bag: the JPEG frames of the console, published only while the record process runs. When a bag
        # is played back (no raw image arrives) the same topic feeds the camera view.
        self.cam_raw_time, self.cam_replay_time = 0.0, 0.0
        self.pub_jpeg = self.create_publisher(CompressedImage, "/camera/image_jpeg", 10)
        self.create_subscription(CompressedImage, "/camera/image_jpeg", self.on_jpeg, 10)
        self.create_timer(0.1, self.publish_jpeg)
        self.pub = self.create_publisher(TwistStamped, "/cmd_vel", 10)
        self.create_timer(0.05, self.publish_cmd)
        # autonomous commands (Nav2 velocity_smoother) are forwarded unless the joystick is in use
        self.nav_cmd_time = 0.0
        self.create_subscription(TwistStamped, "/cmd_vel_nav", self.on_nav_cmd, 10)
        self.plan = None
        self.create_subscription(NavPath, "/plan", self.on_plan, 10)
        self.goal = None                  # dict: xy, yaw, status, remaining, t
        self.goal_handle = None
        self.nav_client = None
        try:
            from nav2_msgs.action import NavigateToPose
            from rclpy.action import ActionClient
            self.NavigateToPose = NavigateToPose
            self.nav_client = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        except ImportError:
            self.get_logger().warn("nav2_msgs not found: map goals are disabled")
        # sound-source search (nlos_search): state, start / stop
        self.search = None
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "/search/state", self.on_search, latched)
        from std_srvs.srv import Trigger
        self.Trigger = Trigger
        self.search_start = self.create_client(Trigger, "/search/start")
        self.search_stop = self.create_client(Trigger, "/search/stop")
        self.pub_method = self.create_publisher(String, "/search/method", latched)
        self.map_msg = None                        # latest /map, for saving
        from std_srvs.srv import Empty
        self.Empty = Empty
        self.reset_client = self.create_client(Empty, "/rtabmap/reset")

    # ---- ROS callbacks ---------------------------------------------------------------------------------
    def on_map(self, msg):
        """Packs /map for /api/map: a 32-byte little-endian header (uint32 seq, width, height; float32 resolution m,
        origin x, origin y (m, map frame), origin yaw (rad), 0) and the int8 cells, row 0 = bottom (smallest y)."""
        i = msg.info
        head = struct.pack("<IIIfffff", self.map_seq + 1, i.width, i.height, i.resolution,
                           i.origin.position.x, i.origin.position.y, yaw_of(i.origin.orientation), 0.0)
        d = msg.data
        body = d.tobytes() if hasattr(d, "tobytes") else bytes((v & 0xFF) for v in d)
        with self.lock:
            self.map_seq += 1
            self.map_bytes = head + body
            self.map_msg = msg
            self.map_info = [i.width, i.height, round(i.resolution, 3)]
        self.rates["map"].tick()

    def on_scan(self, msg):
        with self.lock:
            self.scan = msg
        self.rates["scan"].tick()

    def on_odom(self, msg):
        with self.lock:
            self.odom = msg
        self.rates["odom"].tick()

    def on_joints(self, msg):
        with self.lock:
            self.joints = msg
        self.rates["joints"].tick()

    def on_nav_cmd(self, msg):
        """Forwards Nav2's /cmd_vel_nav to /cmd_vel, except within cmd_timeout + 0.2 s of a joystick command and
        during the emergency stop."""
        manual = time.monotonic() - self.cmd_time < self.cmd_timeout + 0.2 or time.monotonic() < self.estop_until
        self.nav_cmd_time = time.monotonic()
        if not manual:
            self.pub.publish(msg)

    def on_search(self, msg):
        """/search/state carries the search node's state as a JSON string."""
        try:
            s = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.search = s

    def call_trigger(self, client):
        """Calls a std_srvs/Trigger service of the search node and waits up to 5 s: (success, message)."""
        if not client.service_is_ready():
            return False, "Search node is not running (search.launch.py)"
        fut = client.call_async(self.Trigger.Request())
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 5.0:
            time.sleep(0.05)
        if not fut.done():
            return False, "No response"
        r = fut.result()
        return r.success, r.message

    def on_plan(self, msg):
        """Nav2 /plan as a flat [x0, y0, x1, y1, ...] list (m), every second pose."""
        pts = [(round(p.pose.position.x, 3), round(p.pose.position.y, 3)) for p in msg.poses[::2]]
        with self.lock:
            self.plan = [v for xy in pts for v in xy]

    # ---- Nav2 goals ---------------------------------------------------------------------------------------
    def send_goal(self, x, y, yaw):
        """NavigateToPose goal at (x, y) m in the map frame, heading yaw rad; progress lands in `goal`."""
        if self.nav_client is None or not self.nav_client.server_is_ready():
            return False, "Nav2 is not running"
        goal = self.NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z, goal.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        with self.lock:
            self.goal = {"xy": [round(x, 3), round(y, 3)], "yaw": round(yaw, 3), "status": "Sent", "remaining": None}
            self.plan = None
        fut = self.nav_client.send_goal_async(goal, feedback_callback=self.on_goal_feedback)
        fut.add_done_callback(self.on_goal_accepted)
        return True, "Goal sent"

    def on_goal_accepted(self, fut):
        h = fut.result()
        if not h.accepted:
            with self.lock:
                if self.goal:
                    self.goal["status"] = "Rejected"
            return
        self.goal_handle = h
        with self.lock:
            if self.goal:
                self.goal["status"] = "Moving"
        h.get_result_async().add_done_callback(self.on_goal_result)

    def on_goal_feedback(self, fb):
        with self.lock:
            if self.goal:
                self.goal["remaining"] = round(fb.feedback.distance_remaining, 2)

    def on_goal_result(self, fut):
        from action_msgs.msg import GoalStatus
        st = fut.result().status
        text = {GoalStatus.STATUS_SUCCEEDED: "Arrived", GoalStatus.STATUS_CANCELED: "Canceled",
                GoalStatus.STATUS_ABORTED: "Failed"}.get(st, "Ended")
        with self.lock:
            if self.goal:
                self.goal["status"] = text
        self.goal_handle = None

    def cancel_goal(self):
        h = self.goal_handle
        if h is None:
            return False, "No active goal"
        h.cancel_goal_async()
        return True, "Cancel requested"

    def on_doa(self, msg):
        with self.lock:                   # mic_array is not rotated against base_link: robot-relative heading
            self.doa = (yaw_of(msg.pose.orientation), time.monotonic())

    def on_spec(self, msg):
        """Direction spectrum of the acoustic model; its rate is shown as the microphone array's ("doa")."""
        with self.lock:
            self.doa_spec = list(msg.data)
        self.rates["doa"].tick()

    def on_mic(self, msg):
        with self.lock:
            self.mic_db = [round(v, 1) for v in msg.data]

    def on_active(self, msg):
        self.doa_active = bool(msg.data)

    def on_image(self, msg):
        with self.lock:
            self.cam_msg = msg
            self.cam_raw_time = time.monotonic()
        self.rates["camera"].tick()

    def on_jpeg(self, msg):
        """A recorded camera frame (bag playback). Ignored while the live camera runs: then it is our own frame."""
        if time.monotonic() - self.cam_raw_time < 1.0:
            return
        with self.lock:
            self.cam_jpeg, self.cam_replay_time = bytes(msg.data), time.monotonic()
        self.rates["camera"].tick()

    def publish_jpeg(self):
        """10 Hz timer: while the record process runs and live frames arrive, each new frame goes out as JPEG on
        /camera/image_jpeg (with the raw frame's header) for the bag."""
        if not self.procs.running("record") or time.monotonic() - self.cam_raw_time > 1.0:
            return
        with self.lock:
            msg = self.cam_msg
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp == getattr(self, "cam_pub_stamp", None):
            return
        jpeg = self.camera_jpeg()
        if jpeg is None:
            return
        out = CompressedImage()
        out.header, out.format, out.data = msg.header, "jpeg", jpeg
        self.pub_jpeg.publish(out)
        self.cam_pub_stamp = stamp

    def publish_cmd(self):
        """20 Hz timer, the safety rule of manual driving: the joystick command is published only while it keeps
        arriving. After `cmd_timeout` s without one, a single zero command is sent and publishing stops; the
        controller (cmd_vel_timeout) and the Nano firmware (300 ms) stop on their own as well. During the emergency
        stop zero is published."""
        with self.lock:
            v, w = self.cmd
            if time.monotonic() < self.estop_until:      # emergency stop: zero, whatever else arrives
                v = w = 0.0
            elif time.monotonic() - self.cmd_time >= self.cmd_timeout:
                if not self.cmd_active:
                    return
                self.cmd_active = False
                v = w = 0.0
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame
        msg.twist.linear.x = v
        msg.twist.angular.z = w
        self.pub.publish(msg)

    # ---- data for the page --------------------------------------------------------------------------------
    def lookup(self, target, source):
        """Latest TF of `source` in `target` as (x m, y m, yaw rad), or None."""
        try:
            t = self.tf.lookup_transform(target, source, Time())
        except Exception:
            return None
        tr = t.transform
        return tr.translation.x, tr.translation.y, yaw_of(tr.rotation)

    def frames(self):
        """Pose of each shown frame in base_link: [x, y, z, qx, qy, qz, qw]."""
        out = {}
        for name in FRAMES:
            try:
                t = self.tf.lookup_transform(self.base_frame, name, Time()).transform
            except Exception:
                continue
            p, q = t.translation, t.rotation
            out[name] = [round(v, 5) for v in (p.x, p.y, p.z, q.x, q.y, q.z, q.w)]
        return out

    def scan_points(self, scan):
        """LiDAR points in base_link (every second ray), and the nearest return."""
        lt = self.lookup(self.base_frame, scan.header.frame_id) or (0.0, 0.0, 0.0)
        lx, ly, lyaw = lt
        r = np.asarray(scan.ranges, dtype=np.float32)
        a = scan.angle_min + np.arange(len(r)) * scan.angle_increment
        ok = np.isfinite(r) & (r > scan.range_min) & (r < scan.range_max)
        nearest = None
        if ok.any():
            k = int(np.argmin(np.where(ok, r, np.inf)))
            nearest = [round(float(r[k]), 3), round(math.degrees(a[k] + lyaw), 1)]
        idx = np.nonzero(ok)[0][::2]
        x = r[idx] * np.cos(a[idx] + lyaw) + lx
        y = r[idx] * np.sin(a[idx] + lyaw) + ly
        pts = np.round(np.stack([x, y], 1), 3).ravel().tolist()
        return pts, {"n": int(ok.sum()), "nearest": nearest, "max_range": round(float(scan.range_max), 1)}

    def state(self):
        """One message of /api/stream. Pose [x m, y m, yaw rad] is in the map frame, or in odom without a map;
        scan points and frames are in base_link, the sound direction (audio.doa, rad) is relative to the robot."""
        frame, pose = "map", self.lookup("map", self.base_frame)
        if pose is None:
            frame, pose = "odom", self.lookup("odom", self.base_frame)
        with self.lock:
            scan, odom, joints, seq = self.scan, self.odom, self.joints, self.map_seq
            fresh = time.monotonic() - self.cmd_time < self.cmd_timeout
            cmd = self.cmd if fresh else (0.0, 0.0)
            doa = None
            if self.doa is not None and time.monotonic() - self.doa[1] < 1.5:
                doa = [round(self.doa[0], 3), round(time.monotonic() - self.doa[1], 2)]
            spec = self.doa_spec[::5] if self.doa_spec else None          # 72 bins, 5 deg
            mic = self.mic_db
            cam = self.cam_msg
            map_info = self.map_info
        s = {"t": time.time(), "frame": frame if pose else None,
             "pose": [round(v, 3) for v in pose] if pose else None, "map_seq": seq, "map_info": map_info,
             "cmd": cmd, "limits": [self.max_lin, self.max_ang],
             "save": self.map_msg is not None, "reset": self.reset_client.service_is_ready(),
             "rates": {k: r.report() for k, r in self.rates.items()},
             "frames": self.frames(), "sys": self.sys.data,
             "search": self.search_summary(), "graph": self.ros_graph(), "procs": self.procs.status(),
             "nav": {"ready": self.nav_client is not None and self.nav_client.server_is_ready(),
                     "goal": self.goal, "plan": self.plan,
                     "active": time.monotonic() - self.nav_cmd_time < 0.5}}
        if scan is not None:
            s["scan"], s["scan_info"] = self.scan_points(scan)
        if odom is not None:
            tw = odom.twist.twist
            s["odom"] = {"v": round(tw.linear.x, 3), "w": round(tw.angular.z, 3)}
        if joints is not None:
            rad = float(self.robot.get("wheel_radius", 0.03325))
            wheels = {}
            for n, v in zip(joints.name, joints.velocity):
                side = "left" if n.startswith("left") else "right" if n.startswith("right") else None
                if side:
                    wheels[side] = round(v * rad, 3)
            s["wheels"] = wheels
        s["audio"] = {"doa": doa, "active": self.doa_active, "spectrum": spec, "mic_db": mic}
        if cam is not None:
            s["camera"] = {"w": cam.width, "h": cam.height}
        return s

    # topics whose publisher / subscriber counts the pipeline view lists
    GRAPH_TOPICS = ["/scan", "/map", "/odom", "/odom_wheel", "/imu/data", "/joint_states", "/acoustic/spectrum", "/acoustic/spectrum", "/acoustic/spectrum_early", "/camera/image_raw",
                    "/search/state", "/cmd_vel_nav", "/cmd_vel", "/plan", "/tf"]

    def ros_graph(self):
        """Running nodes and publisher / subscriber counts of the pipeline topics (cached 2 s)."""
        now = time.monotonic()
        if now - getattr(self, "_graph_t", 0) < 2.0:
            return self._graph
        try:
            nodes = sorted(n if ns == "/" else ns.rstrip("/") + "/" + n for n, ns in self.get_node_names_and_namespaces())
            topics = {t: [self.count_publishers(t), self.count_subscribers(t)] for t in self.GRAPH_TOPICS}
        except Exception:
            nodes, topics = [], {}
        self._graph, self._graph_t = {"nodes": nodes, "topics": topics}, now
        return self._graph

    def search_summary(self):
        """Search state without the prediction and the hypotheses (served by /api/search_pred and /api/search_hyp);
        pred_t / hyp_t change when there are new ones to fetch."""
        with self.lock:
            s = self.search
        if s is None:
            return {"ready": self.search_start.service_is_ready()}
        out = {k: v for k, v in s.items() if k not in ("pred", "hyp")}
        out["ready"] = self.search_start.service_is_ready()
        out["pred_t"] = s.get("pred_id") if "pred" in s else None
        out["hyp_t"] = s.get("pred_id") if "hyp" in s else None
        return out

    def robot_info(self):
        """Robot geometry for /api/robot: chassis and wheels from robot.yaml, the meshes found in nlos_bringup/meshes
        and the four microphones (base_link, m; positions written here, not read from a file)."""
        return {"chassis": self.robot.get("chassis"), "wheel_radius": self.robot.get("wheel_radius"),
                "wheel_separation": self.robot.get("wheel_separation"),
                "meshes": [{"name": n, "link": l, "color": c} for n, l, c in MESHES
                           if os.path.exists(os.path.join(self.mesh_dir, n + ".stl"))],
                "mics": [{"name": "FL", "xy": [0.033, 0.033]}, {"name": "FR", "xy": [0.033, -0.033]},
                         {"name": "RR", "xy": [-0.033, -0.033]}, {"name": "RL", "xy": [-0.033, 0.033]}]}

    def camera_jpeg(self):
        """Latest frame as JPEG bytes (scaled to camera_width, quality jpeg_quality, encoded once per frame), the
        recorded frame during bag playback, or None."""
        if cv2 is None:
            return None
        with self.lock:
            msg = self.cam_msg
            if time.monotonic() - self.cam_replay_time < 2.0 and time.monotonic() - self.cam_raw_time > 1.0:
                return self.cam_jpeg                     # bag playback: the recorded frame as it is
        if msg is None:
            return None
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        if stamp == self.cam_jpeg_stamp:
            return self.cam_jpeg
        try:
            img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
            img = img.reshape(msg.height, msg.width, 3)
            if msg.encoding == "rgb8":
                img = img[:, :, ::-1]
            if msg.width > self.cam_width:
                img = cv2.resize(img, (self.cam_width, int(msg.height * self.cam_width / msg.width)),
                                 interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_q])
        except Exception:
            return None
        if ok:
            self.cam_jpeg, self.cam_jpeg_stamp = buf.tobytes(), stamp
        return self.cam_jpeg

    def set_cmd(self, v, w):
        """Joystick command (m/s, rad/s), clipped to max_linear / max_angular; zero during the emergency stop."""
        v = max(-self.max_lin, min(self.max_lin, float(v)))
        w = max(-self.max_ang, min(self.max_ang, float(w)))
        with self.lock:
            if time.monotonic() < self.estop_until:
                v = w = 0.0
            self.cmd, self.cmd_time, self.cmd_active = (v, w), time.monotonic(), True

    def estop(self):
        """Emergency stop: everything that can move the robot is told to stop. The velocity command is held at zero
        for 2 s (during which Nav2's commands are not forwarded and joystick commands are ignored), the search is
        stopped (it cancels its own Nav2 goal) and a goal set from the console is canceled."""
        with self.lock:
            self.estop_until = time.monotonic() + 2.0
            self.cmd, self.cmd_time, self.cmd_active = (0.0, 0.0), time.monotonic(), True
            running = bool((self.search or {}).get("running"))
        done = ["Zero speed"]
        if running and self.search_stop.service_is_ready():
            self.search_stop.call_async(self.Trigger.Request())
            done.append("Search stopped")
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()
            done.append("Nav2 goal canceled")
        self.get_logger().warn("emergency stop from the console: " + ", ".join(done))
        return True, " · ".join(done)

    def reset_map(self):
        """Erase the SLAM map and start it again at the robot's current pose (RTAB-Map's reset service), for the start
        of a run after the robot was carried to its place. Refused while a search runs or a Nav2 goal is active:
        their targets are in the old map."""
        with self.lock:
            phase = (self.search or {}).get("phase")
        if phase in ("listen", "plan", "move"):
            return False, "Cannot reset during a search (stop the search first)"
        if self.goal_handle is not None:
            return False, "Nav2 goal active (cancel the goal first)"
        if not self.reset_client.service_is_ready():
            return False, "SLAM is not running"
        fut = self.reset_client.call_async(self.Empty.Request())
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 5.0:
            time.sleep(0.05)
        if not fut.done():
            return False, "No response"
        return True, "New map started at the current pose"

    def save_map(self):
        """Write the latest /map as a map_server pair (.pgm + .yaml): occupied (>= 65) black, free (<= 25) white,
        the rest (unknown) gray; the image's first row is the map's top (largest y)."""
        with self.lock:
            m = self.map_msg
        if m is None:
            return False, "No map received yet (SLAM is not running)"
        os.makedirs(self.map_dir, exist_ok=True)
        name = os.path.join(self.map_dir, time.strftime("map_%Y%m%d_%H%M%S"))
        i = m.info
        a = np.asarray(m.data, np.int8).reshape(i.height, i.width)
        img = np.full(a.shape, 205, np.uint8)
        img[(a >= 0) & (a <= 25)] = 254
        img[a >= 65] = 0
        with open(name + ".pgm", "wb") as f:
            f.write(("P5 %d %d 255" % (i.width, i.height)).encode() + bytes([10]))
            f.write(img[::-1].tobytes())
        lines = ["image: %s.pgm" % os.path.basename(name), "mode: trinary", "resolution: %.4f" % i.resolution,
                 "origin: [%.4f, %.4f, %.4f]" % (i.origin.position.x, i.origin.position.y, yaw_of(i.origin.orientation)),
                 "negate: 0", "occupied_thresh: 0.65", "free_thresh: 0.25", ""]
        with open(name + ".yaml", "w") as f:
            f.write(chr(10).join(lines))
        return True, os.path.basename(name) + ".pgm / .yaml"


def make_handler(node, web_dir):
    """HTTP request handler bound to `node`; the pages and scripts of WEB_FILES are read from `web_dir`.

      GET  /api/stream         server-sent events, 10 Hz: Console.state() as JSON
      GET  /api/map?seq=N      latest /map as binary (see Console.on_map); 204 if the client already has seq N
      GET  /api/robot          chassis, wheels, available meshes, microphone positions (Console.robot_info)
      GET  /api/camera.mjpg    camera as MJPEG, at most 10 fps
      GET  /api/search_pred    mean predicted free space of the last decision (base64, one byte per model cell)
      GET  /api/search_hyp     every map hypothesis of the last decision (base64 bits), for the presentation screen
      GET  /meshes/<name>.stl  display mesh; ?parts returns its size and piece count, ?part=k its k-th piece
      POST /api/cmd            {"v": m/s, "w": rad/s} joystick command (Console.set_cmd)
      POST /api/estop          emergency stop (Console.estop)
      POST /api/goal           {"x": m, "y": m (map frame), "yaw": rad} Nav2 goal; POST /api/goal_cancel cancels it
      POST /api/proc           {"name": a key of PROCS, "action": "start" | "stop"}
      POST /api/search_start   {"method": ...} is published on /search/method, then /search/start is called
      POST /api/search_stop    /search/stop
      POST /api/save_map       latest /map -> map_dir/map_<date>_<time>.pgm / .yaml (Console.save_map)
      POST /api/reset_map      RTAB-Map reset (Console.reset_map)
    POST answers are {"ok": bool, "text": message} (/api/cmd answers {}); a malformed body gets 400.
    """
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if node.log_requests:
                node.get_logger().info("%s %s" % (self.address_string(), fmt % args))

        def send(self, code, body=b"", ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            try:
                if path in WEB_FILES:
                    name, ctype = WEB_FILES[path]
                    with open(os.path.join(web_dir, name), "rb") as f:
                        self.send(200, f.read(), ctype)
                elif path == "/api/stream":
                    self.stream()
                elif path == "/api/map":
                    q = self.path.split("seq=")
                    have = int(q[1]) if len(q) > 1 and q[1].isdigit() else -1
                    with node.lock:
                        data, seq = node.map_bytes, node.map_seq
                    if data is None or seq == have:
                        self.send(204)
                    else:
                        self.send(200, data, "application/octet-stream")
                elif path == "/api/robot":
                    self.send(200, json.dumps(node.robot_info()).encode())
                elif path == "/api/search_hyp":
                    with node.lock:
                        s = node.search
                    if s and "hyp" in s:
                        self.send(200, json.dumps(dict(s["hyp"], t=s.get("pred_id"), grid=s.get("grid"))).encode())
                    else:
                        self.send(204)
                elif path == "/api/search_pred":
                    with node.lock:
                        s = node.search
                    if s and "pred" in s:
                        self.send(200, json.dumps({"t": s.get("pred_id"), "grid": s.get("grid"), "pred": s["pred"]}).encode())
                    else:
                        self.send(204)
                elif path.startswith("/meshes/") and path.endswith(".stl"):
                    name = path[len("/meshes/"):-4]
                    fn = os.path.join(node.mesh_dir, name + ".stl")
                    # ?part=k serves the k-th MESH_PART-byte piece, ?parts returns the count: large
                    # single binary responses stall in some browsers behind security software
                    if name.replace("_", "").isalnum() and os.path.exists(fn):
                        q = self.path.split("?")[1] if "?" in self.path else ""
                        size = os.path.getsize(fn)
                        if q == "parts":
                            self.send(200, json.dumps({"size": size, "parts": -(-size // MESH_PART)}).encode())
                        else:
                            t0 = time.monotonic()
                            with open(fn, "rb") as f:
                                if q.startswith("part="):
                                    f.seek(int(q[5:]) * MESH_PART)
                                    data = f.read(MESH_PART)
                                else:
                                    data = f.read()
                            self.send(200, data, "application/octet-stream")
                            if node.log_requests:
                                node.get_logger().info("sent %s %s in %.2f s" % (name, q, time.monotonic() - t0))
                    else:
                        self.send(404)
                elif path == "/api/camera.mjpg":
                    self.mjpeg()
                else:
                    self.send(404)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def stream(self):
            """Server-sent events until the client goes away (the write then raises)."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            while True:
                data = json.dumps(node.state(), separators=(",", ":")).encode()
                self.wfile.write(b"data: " + data + b"\n\n")
                self.wfile.flush()
                time.sleep(0.1)

        def mjpeg(self):
            """multipart/x-mixed-replace stream: each new JPEG once, checked every 0.1 s."""
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = None
            while True:
                jpg = node.camera_jpeg()
                if jpg is not None and jpg is not last:
                    last = jpg
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg))
                    self.wfile.write(jpg + b"\r\n")
                    self.wfile.flush()
                time.sleep(0.1)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            body = self.rfile.read(n) if n else b"{}"
            try:
                if self.path == "/api/cmd":
                    d = json.loads(body or b"{}")
                    node.set_cmd(d.get("v", 0.0), d.get("w", 0.0))
                    self.send(200, b"{}")
                elif self.path == "/api/estop":
                    ok, text = node.estop()
                    self.send(200, json.dumps({"ok": ok, "text": text}).encode())
                elif self.path == "/api/save_map":
                    ok, text = node.save_map()
                    self.send(200, json.dumps({"ok": ok, "text": text}).encode())
                elif self.path == "/api/reset_map":
                    ok, text = node.reset_map()
                    self.send(200, json.dumps({"ok": ok, "text": text}).encode())
                elif self.path == "/api/goal":
                    d = json.loads(body or b"{}")
                    ok, text = node.send_goal(d["x"], d["y"], d.get("yaw", 0.0))
                    self.send(200, json.dumps({"ok": ok, "text": text}).encode())
                elif self.path == "/api/goal_cancel":
                    ok, text = node.cancel_goal()
                    self.send(200, json.dumps({"ok": ok, "text": text}).encode())
                elif self.path == "/api/proc":
                    d = json.loads(body or b"{}")
                    fn = node.procs.start if d.get("action") == "start" else node.procs.stop
                    ok, text = fn(d.get("name", ""))
                    self.send(200, json.dumps({"ok": ok, "text": text}).encode())
                elif self.path in ("/api/search_start", "/api/search_stop"):
                    method = json.loads(body or b"{}").get("method")
                    if method and self.path.endswith("start"):
                        node.pub_method.publish(String(data=str(method)))
                        time.sleep(0.3)               # reaches the search node before the start call
                    ok, text = node.call_trigger(node.search_start if self.path.endswith("start") else node.search_stop)
                    self.send(200, json.dumps({"ok": ok, "text": text}).encode())
                else:
                    self.send(404)
            except (ValueError, TypeError, KeyError):
                self.send(400)
            except (BrokenPipeError, ConnectionResetError):
                pass
    return Handler


def main():
    rclpy.init()
    node = Console()
    web_dir = os.path.join(get_package_share_directory("nlos_viewer"), "web")
    ThreadingHTTPServer.daemon_threads = True
    server = ThreadingHTTPServer(("0.0.0.0", node.port), make_handler(node, web_dir))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    node.get_logger().info("console on http://<this robot>:%d" % node.port)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        node.procs.stop_all()
        node.set_cmd(0.0, 0.0)
        node.publish_cmd()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
