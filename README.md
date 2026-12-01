# Generative Survivor Search

A ground robot that searches a disaster site for a person calling from behind a wall, starting without a map. At each stop it listens, generates possible maps of the space its LiDAR has not seen, computes where the voice can be on each map, and drives toward the most likely place until it declares arrival. Graduation project at Chung-Ang University, August to November 2026.

<img src="docs/scene.png" width="675" alt="A robot with a microphone array in a corridor; a person calls from a room behind a wall, and the sound reaches the robot through the door">

In 240 simulated searches on maps not used in training, with the source recognized on sight and a listen every 5 grid cells (1 m) while moving, the search reached an SPL of 0.923, against 0.808 for following the heard direction and 0.581 for searching without sound. In a building corridor, with a speaker playing speech behind a corner of lockers, the robot started without a map and declared arrival after 3.8 m and 63.5 s.

**Technical summary**

- **Acoustic model trained on wave simulations.** A causal network separates up to three sources in four-channel audio and gives each a direction of arrival and its activity. The training sound comes from 2D wave simulations that include diffraction.
- **Generated maps of the unseen space.** A conditional U-Net with 10 DDIM steps draws eight possible maps from the SLAM map and keeps every observed cell.
- **Source posterior computed, not learned.** On each map, the shortest free path gives the direction the sound should arrive from; the measured errors of the acoustic model turn what was heard into a posterior over source cells and a weight for the map.
- **The robot from chassis to software.** ROS 2 Jazzy on a Jetson Orin Nano, a C++ ros2_control interface and a C++ camera node, Arduino firmware for the wheel speed loop.

## Problem and users

At a disaster site the maps of a building may no longer match it, and LiDAR and cameras cannot see a person behind a wall. Sound still reaches the robot, but it arrives through doors and around corners, so its direction points at an opening, not at the person, and following it straight leads into walls. BCNav, a robot that learned to follow sound directions from depth images, reached the source in every trial in a straight corridor and in 20 % of the trials around a corner ([Kang et al., RO-MAN 2026](https://arxiv.org/abs/2609.37084)). A search robot needs both the structure of the space and the sound, before most of the building has been seen.

## Design requirements

- **No prior map.** The robot builds its map as it goes.
- **Sound that bends.** Behind a wall the direction of arrival is the direction of an opening; the search models the path the sound takes.
- **More than one sound.** Other sources are separated and the human one is picked.
- **Arrival by sound alone.** The robot cannot recognize the person by sight, so it decides from what it hears when it has arrived.
- **On the robot.** Map generation and the decision run on the Jetson within a stop.

## System architecture

<img src="docs/system.png" alt="Where each part runs: sensors and ROS 2 nodes on the Jetson, the acoustic model on a GPU PC, the wheel speed loop on an Arduino Nano">

The Jetson Orin Nano runs the sensors, RTAB-Map, the EKF, Nav2 and the search node. The acoustic model runs as an HTTP service on a GPU PC because its Mamba layers need a CUDA build the robot computer does not have; after each stop the robot sends the last 3.02 s of its four raw microphone channels. An Arduino Nano closes the speed loop of the wheels. Nav2's velocity commands pass through the web console, which forwards them to the wheels unless the joystick or the stop button is in use.

RTAB-Map was chosen over slam_toolbox and Cartographer on simulated runs of this robot in a 20 m corridor with one corner: its pose error was 0.007 m with door recesses and 0.029 m with bare walls, against 0.077 and 2.49 m for slam_toolbox and 0.103 and 0.44 m for Cartographer, and it keeps adding scans while the robot turns in place.

Existing tools are RTAB-Map, robot_localization, Nav2, ros2_control, BEATs and the LiDAR driver. The network in `sim/net/` is the one of [live-caption-device](https://github.com/Kwon-Junhyeong/live-caption-device), the camera's white point and color matrices come from the Raspberry Pi tuning file of the OV5647 (libcamera), and the web console bundles three.js and the Pretendard font; the rest of `robot/` and `sim/` was written for this project.

## Robot hardware

<img src="docs/hardware.png" width="808" alt="The robot drawn from its URDF meshes: microphone array on top, LiDAR below it, Jetson, camera and two encoder motors; the parts hidden in this view (IMU, motor driver, Arduino Nano, motor battery, BMS, UPS power module) tinted with dashed outlines">

A four-deck differential-drive chassis (247 × 215 mm, printed in PLA) carries two JGB37-520 gear motors with encoders (990 counts per wheel turn), a Cytron MDD10A driver and an Arduino Nano. A 4S 18650 pack with a 40 A BMS supplies the motors, and a UPS power module with three 21700 cells supplies the Jetson. The four microphones of the ReSpeaker XVF3800 sit on a 66 mm square and are recorded raw at 16 kHz, before the board's own processing, because the acoustic model was trained on the geometry of the bare array. The LiDAR, the microphones and the BNO085 IMU sit above the center of rotation.

## Low-level control and serial protocol

The hardware interface (`robot/nlos_base`, C++) is a ros2_control system plugin. Every control cycle (50 Hz) it sends the wheel velocities of `diff_drive_controller` to the Arduino Nano and turns the returned encoder totals into wheel positions and velocities.

| Direction | Line | When |
|---|---|---|
| Jetson to Nano | `v <left> <right>` | wheel speed targets in encoder counts per second, every control cycle |
| Nano to Jetson | `e <left> <right> <ms>` | cumulative encoder counts and the Nano's time, every 20 ms |
| Nano to Jetson | `# READY NANO JETSON DRIVE v1` | once at boot |

The firmware runs a PI loop per wheel and stops both wheels when no valid line arrives for 300 ms, so a crashed Jetson cannot leave the robot driving. The EKF takes the heading from the IMU because the wheel odometry overestimated the yaw rate by 4.5 %. The camera node (`robot/nlos_camera`, C++) reads RAW10 frames through V4L2 and does the color processing and exposure control in software. The serial protocol has gtest unit tests.

## Acoustic model

<img src="docs/hear.png" alt="One listen of a simulated search: four microphone signals, the backbone, the three heads with the separated signal, direction and activity of each slot, and the BEATs human-sound score that picks the target slot">

**Training sound.** The image-source method models reflections only, but behind a wall the first sound to reach the robot has been diffracted at a door edge. The impulse responses therefore come from a 2D finite-difference time-domain solver (`sim/fdtd.py`) on a 1.1 cm grid, valid to 2.8 kHz (11 points per wavelength, phase-speed error within 1 %). Each of 156 generated layouts holds 4 sources and 200 receivers, and the responses of all sources are stored at every receiver, so scenes with one or two sources are mixed during training from speech, disaster sounds (knocking, crying, coughing) and interferers.

**Model.** The STFT of the four channels (85 bins from 156 to 2781 Hz) goes through an online SpatialNet with Mamba layers: a causal convolution and eight pairs of cross-band and narrow-band blocks (1.9 M parameters, causal layers). Three output slots each hold a separated signal, an interchannel phase difference decoded into a direction, and frame activity; permutation-invariant training ties the three outputs of a slot to one source.

**Which direction.** After a bend the first wavefront is weak, and a stronger reflection can arrive later. The model estimates both the first-arrival direction and the dominant one, which carries the most energy. On the test maps, with two sources, the dominant direction was within 15° in 86, 81 and 64 % of the cases (line of sight, one bend, two or more bends), against 70, 51 and 36 % for the first arrival and 60, 57 and 39 % for SRP-PHAT on the mixture; the search uses the dominant direction.

**Which source.** BEATs fine-tuned on AudioSet scores each separated signal with the largest probability of 26 human vocal classes. Among the slots active in at least a tenth of the frames, the one with the highest score becomes the target if its score is 0.5 or more; otherwise the target counts as not heard at that stop. With two sources, the AUC between human and other sounds was 0.639 on the mixture and 0.762 on the separated signals.

**What the search receives.** The errors of the final model, measured on 2,160 sources of the validation maps (direction error per path class, detection probability per path class and length), are the likelihood of the search.

## Map hypotheses and the source posterior

<img src="docs/maps.png" alt="The SLAM map, a small U-Net, the source posterior on four of the eight generated maps with their weights, and the weighted sum with the true source and the next goal">

**Why generative.** Beyond the edge of the LiDAR map a corridor may turn left or split into a T. A model that predicts an occupancy probability per cell averages such layouts into a blur in which shortest paths, and so arrival directions, become unreliable. A conditional diffusion model draws one consistent layout at a time.

**Why sound is not an input of the map model.** Once a map is fixed, the posterior over source cells is computed exactly, so a network that drew sources would only add sampling variance. Weighting maps drawn from the sound by the likelihood of the same sound would count it twice and make the posterior too narrow. Without sound the training data needs no wave simulation: 30,000 generated layouts, 240,000 observations with 1 to 14 stops.

**Map model.** A conditional U-Net (32 to 256 channels, self-attention at 16 × 16, 10.3 M parameters) takes the noisy map and the observed free and occupied cells; 105,000 iterations, EMA weights. Each hypothesis is drawn with 10 DDIM steps (in simulation, 10 steps lost nothing against 20: SPL 0.885 and 0.886), and at every step the observed cells are set back to their observed values, as in SceneSense, so every map agrees with what the LiDAR saw. On the Jetson the eight maps and their posteriors take 0.96 s.

**Posterior.** On a 128 × 128 grid of 0.2 m cells, Dijkstra from each listening point gives every cell its arrival direction: the direction of the farthest cell on the shortest free path that the robot can still see. The likelihood of a report (heard from a direction, or not heard) comes from the measured tables, with 5 % of reports from any direction and a probability of 0.2 that the source is silent during a listen. Each map's posterior is exact, its weight is its marginal likelihood, and the source posterior is the weighted mixture.

**Decision.** Twelve pairs of a map and a source cell are drawn from the posterior, and each frontier costs the travel to it plus the mean travel from it to the drawn sources on their maps. The robot drives toward the cheapest frontier, at most 15 cells (3 m along an axis) along the path and through observed free space only; without recognition on sight, as on the robot, it heads for the peak of the posterior instead when at least half of the posterior lies in observed space it can reach. It declares arrival when the posterior mass within 1 m reaches 0.8 (radius and threshold chosen on the validation maps).

## Search node

The search node (`robot/nlos_search`) repeats three phases. **Listen**: the robot stands for 3.3 s and the last 3.02 s go to the acoustic model; a listen that brings nothing back is repeated, and the search stops after three in a row. **Plan**: the SLAM map becomes the 0.2 m grid, the eight maps are generated and the decision is made. **Move**: a waypoint at most 15 cells (3 m along an axis) along the path goes to Nav2. While moving, it decides again when the target turns out to be a wall or a dead end, a wall appears next to the waypoint, or 8 m² of new area opens up. Waypoints Nav2 fails to reach are kept out of later paths, and tried once more when nothing else is left.

The robot's decision code is a port of the simulation's. On 16 simulated episodes, given the same map, reports, tables and random state, on the map with every unseen cell free and on the true map, both chose the same goal in 389 of 396 decisions (the other seven: five cells within 0.6 m of each other, two farther apart with the same least cost within 10⁻⁴ cells) and declared arrival at the same step in every episode, both with arrival at a posterior mass of 0.7 within 1 m and with the rule on the goal draws (two thirds of them within 2 m, their medoid within 1 m).

## Results

**Simulation.** 240 episodes on the 60 test maps: the start never sees the source and is at least 6 m of shortest path from it, and half the episodes add a source of another kind. SPL is success weighted by path length. With the source recognized when the robot sees it, and a listen every 5 cells (1 m along an axis) while moving:

<img src="docs/result.png" width="746" alt="SPL of each of the 240 searches for three methods">

| Method | Success | SPL |
|---|---:|---:|
| nearest frontier, no sound | 0.887 | 0.581 |
| follow the heard direction | 1.000 | 0.808 |
| posterior on a map with every unseen cell free | 0.996 | 0.894 |
| posterior on the eight generated maps | 1.000 | 0.923 |
| posterior on the true map | 1.000 | 0.923 |

The posterior adds 0.087 to following the heard direction (95 % interval 0.064 to 0.109, paired bootstrap with 5,000 resamples) and the generated maps add 0.029 more (0.013 to 0.045), matching the true map. With arrival decided by sound alone and listening only at the stops, as on the robot, the search with the generated maps succeeded in 92.5 % of the episodes (SPL 0.665).

**Robot.** In a building corridor a speaker played speech behind a corner of lockers, out of sight from the start. The robot started without a map, listened at five stops and declared arrival after 3.8 m and 63.5 s (outside video at 5× speed):

<img src="docs/run.gif" width="520" alt="The robot drives along the corridor, turns at the corner of the lockers and stops in front of the bay with the speaker">

<img src="docs/run.png" alt="The five stops on the robot's SLAM map with the heard directions and the probability that the source is within 1 m, and the eight maps generated at the first stop">

| Stop | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| heard direction (map frame) | 10° | 14° | 53° | 79° | 86° |
| posterior mass within 1 m | 0.00 | 0.02 | 0.17 | 0.07 | 0.88 |
| estimated source to speaker | 3.5 m | 1.4 m | 1.7 m | 0.4 m | 0.4 m |

The speaker's position was measured in the outside video from the floor tiles and the locker corners seen by the LiDAR.

## Repository structure

| Path | Contents |
|---|---|
| `robot/nlos_bringup` | URDF, launch files and parameters (RTAB-Map, EKF, Nav2, controllers, LiDAR) |
| `robot/nlos_base` | ros2_control hardware interface for the Arduino Nano (C++), gtest of the serial protocol |
| `robot/firmware/nano_drive` | Arduino Nano firmware: encoders, PI speed loop, serial protocol, command timeout |
| `robot/nlos_audio`, `robot/nlos_imu` | capture of the four raw microphone channels, BNO085 driver |
| `robot/nlos_camera` | OV5647 RAW10 camera node (C++), calibration script |
| `robot/nlos_search` | search node: listen, plan, move; map model sampling, posterior and frontier choice |
| `robot/nlos_viewer` | web console served by the robot |
| `sim/fdtd.py`, `sim/gen_ir_data.py`, `sim/gen_data.py`, `sim/sound_sources.py` | wave simulation, impulse responses, generated layouts, sound lists |
| `sim/am_joint.py`, `sim/net/`, `sim/am_server.py` | acoustic model: training, evaluation, measured tables; the HTTP service |
| `sim/gen_data_map.py`, `sim/train_map.py`, `sim/model_map.py`, `sim/model.py` | map model: training data, training, network |
| `sim/posterior.py`, `sim/eval_search_gs.py`, `sim/make_obs_model.py` | posterior, simulated searches, the tables for the robot |
| other files in `sim/` | shared grid, geometry and signal functions, and the earlier sound-conditioned method that `eval_search_gs.py` still imports |

## Setup and run

**Robot** (Ubuntu 24.04, ROS 2 Jazzy on a Jetson Orin Nano). The packages of `robot/` go in `~/Documents/nlos_ws/src`, where the launch files expect them, with a virtual environment in `~/Documents/nlos_ws/venv` that has PyTorch (JetPack 7 wheels) and SciPy and can import the sourced ROS 2 packages (`rclpy`). Add the `pacecat` and `base` packages of the LiDAR driver ([BlueSeaLidar/PacecatLidar2D](https://github.com/BlueSeaLidar/PacecatLidar2D), folder `ros2/`), set the Jetson's wired port to 192.168.158.15/24 for the LiDAR and put its interface name as `adapter` in `config/lidar.yaml`, build the `ch341` serial module that JetPack 7 lacks, give the user access to the Nano's serial device (group `dialout`) and put its path as `serial_port` in `config/robot.yaml`, put the XVF3800 on its 6-channel firmware, flash `robot/firmware/nano_drive`, and put `map_diff.pt` and `obs_model.npz` from the [release](https://github.com/Kwon-Junhyeong/generative-survivor-search/releases/latest) in `models/`.

```sh
cd ~/Documents/nlos_ws && source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src --ignore-src -y    # Nav2, RTAB-Map, robot_localization, ros2_control
colcon build && source install/setup.bash          # then each launch below in its own terminal with both sourced
ros2 launch nlos_bringup mapping.launch.py     # drive, LiDAR, IMU, SLAM, microphones, camera, web console
ros2 launch nlos_bringup nav2.launch.py
ros2 launch nlos_bringup search.launch.py acoustic_url:=http://GPU_PC_IP:8765
# start the search from the web console at http://ROBOT_IP:8080
```

The web console accepts driving commands from anyone who can reach it, so the robot and the GPU PC should share a private network. Its System card tracks only the launch files it started itself: after the terminal commands above it shows them as Off, and starting them there would run them twice. A search started from the card reads `acoustic_url` from `~/Documents/nlos_ws/data/search_params.yaml` (see `search.launch.py`).

**Acoustic model service** (GPU PC with CUDA). Python packages: `torch`, `torchaudio`, `scipy`, `soundfile` and `mamba-ssm` 2.3.2.post1 (for its Mamba-3 layer). Put the BEATs code and the checkpoint `BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt` from [microsoft/unilm](https://github.com/microsoft/unilm/tree/master/beats) and the AudioSet label list `class_labels_indices.csv` in `beats/`, and `am_s2b_best.pt` from the release in `runs/`:

```sh
cd sim && python am_server.py --run s2b --port 8765
```

**Simulation and training** (run from `sim/`; outputs in `../data_*` and `../runs`). The sound recordings are read from `AUDIO_ROOT` (default `~/data`): LibriSpeech (train-clean-100, dev-clean, test-clean) in `source_audio/LibriSpeech/`, ESC-50 in `ESC-50-master/` and NOISEX-92 in `source_audio/NoiSig/noise92/`. The release holds the weights and tables these commands produce; with `am_s2b_errmodel.npz` and `map_diff.pt` in `../runs`, the last three commands run without the others.

```sh
mkdir -p ../runs
python sound_sources.py                    # ../data_ts/sound_manifest.json
python gen_ir_data.py 0 156                # impulse responses of 156 generated layouts (CUDA, about 15 GB)
python am_joint.py prep                    # 16 kHz responses and labels per layout
python am_joint.py train --run s1 --nsrc 1 --steps 12000 --batch 4 --accum 1 --amp 1 --lr 1e-3 --every 500 --log 100
python am_joint.py train --run s2 --nsrc 2 --init s1 --steps 20000 --batch 4 --accum 1 --amp 1 --lr 5e-4 --every 500 --log 100
python am_joint.py train --run s2b --nsrc 2 --init s2 --steps 30000 --batch 4 --accum 1 --amp 1 --lr 5e-4 --every 500 --log 100
python am_joint.py eval --run s2b --nsrc 2 --n 96 --split test      # direction, activity and separation on the test maps
python am_joint.py errmodel --run s2b --nsrc 2 --n 240              # the measured tables of the search
python make_obs_model.py                   # the same tables for the robot (obs_model.npz)
for s in $(seq 0 59); do python gen_data_map.py train $s 500 8; done
python gen_data_map.py val 0 100 8
python train_map.py map_diff diff 105000   # map model (CUDA)
OUT=0.05 python eval_search_gs.py gs_s2 base 60 4 frontier,ev,upost,tpost   # the 240 searches, CPU methods
OUT=0.05 python eval_search_gs.py gs_s2 base_cpost 60 4 upost,cpost        # with the generated maps (GPU; the map noise is not seeded, a rerun gave 0.925)
SPARSE=1 NOSIGHT=1 ARR=mass ARR_R=5 ARR_P=0.8 OUT=0.05 python eval_search_gs.py gs_s2 robot 60 4 cpost   # arrival by sound alone, listening only at the stops (a rerun gave 92.1 %, SPL 0.681)
```

The last argument lists the methods, the rows of the simulation table.
