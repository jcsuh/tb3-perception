"""
Jetson(로봇 모양 TF + D435i)을 실행한다.

TF는 "그 값을 가장 정확히 아는 쪽 하나만" 발행한다.
- base_link -> ... -> camera_link (센서가 로봇에 붙은 위치):
  tb3p URDF + calibration.yaml (프로젝트 A가 추정하는 값). sim:=false라서 설계도는 camera_link까지만 만든다.
- camera_link -> color/depth/accel/gyro/imu (+optical) (카메라 상자 안 렌즈 배치):
  realsense 드라이버가 카메라에 저장된 공장 캘리브레이션 값으로 발행한다.
  (예외: D435i IMU는 공장 보정이 없어서, 카메라-IMU 관계는 Kalibr 결과로 따로 다룬다)

RPi에서는 rpi.launch.py를 실행한다 (TurtleBot3 기본 robot_state_publisher 없음).

사용: ros2 launch tb3p_bringup jetson.launch.py
      카메라 없이 TF만: camera:=false
      카메라 문제 찾기 (깊이 스트림이 안 켜질 때):
        initial_reset:=true                  시작할 때 카메라를 한 번 리셋 (USB 재연결과 같음, 몇 초 더 걸림)
        color:=false                         컬러 영상 끄기 (USB 대역폭·전력 절반 이하)
        depth_profile:=640x480x15            깊이 해상도·주기 낮추기 (기본 848x480x30)
        color_profile:=640x480x15            컬러 해상도·주기 낮추기 (기본 1280x720x30)
      Kalibr 녹화 (IR 카메라 2개 + IMU, 프로젝터 점 무늬 끔):
        ros2 launch tb3p_bringup jetson.launch.py initial_reset:=true color:=false depth:=false \
            infra:=true emitter:=0 infra_profile:=848x480x15
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    description_launch = os.path.join(
        get_package_share_directory('tb3p_description'), 'launch', 'description.launch.py')
    default_calib = os.path.join(
        get_package_share_directory('tb3p_description'), 'config', 'calibration.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('calib_file', default_value=default_calib,
                              description='센서 위치를 읽을 캘리브레이션 YAML 경로'),
        DeclareLaunchArgument('camera', default_value='true',
                              description='false면 D435i 드라이버를 띄우지 않는다'),
        DeclareLaunchArgument('initial_reset', default_value='false',
                              description='true면 시작할 때 카메라를 리셋한다'),
        DeclareLaunchArgument('color', default_value='true', description='컬러 영상 켜기'),
        DeclareLaunchArgument('depth_profile', default_value='848x480x30',
                              description='깊이 영상 폭x높이x주기'),
        DeclareLaunchArgument('color_profile', default_value='1280x720x30',
                              description='컬러 영상 폭x높이x주기'),
        DeclareLaunchArgument('depth', default_value='true', description='깊이 영상 켜기'),
        DeclareLaunchArgument('infra', default_value='false',
                              description='IR 카메라 2개 켜기 (Kalibr 스테레오·카메라-IMU용)'),
        DeclareLaunchArgument('infra_profile', default_value='848x480x30',
                              description='IR 영상 폭x높이x주기'),
        DeclareLaunchArgument('emitter', default_value='1',
                              description='IR 프로젝터 (0 = 끔: Kalibr 때 점 무늬가 태그를 가림)'),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(description_launch),
            launch_arguments={'calib_file': LaunchConfiguration('calib_file'),
                              'sim': 'false',
                              'use_sim_time': 'false'}.items(),
        ),

        # forwarding=False: 위의 calib_file, camera 같은 인자를 그대로 rs_launch.py에 넘기지 않는다.
        # (넘기면 rs_launch.py가 "Parameter ... is not supported" 경고를 잔뜩 찍는다)
        GroupAction(
            [IncludeLaunchDescription(
                PythonLaunchDescriptionSource(os.path.join(
                    get_package_share_directory('realsense2_camera'), 'launch',
                    'rs_launch.py')),
                launch_arguments={'enable_gyro': 'true',
                                  'enable_accel': 'true',
                                  'unite_imu_method': '2'}.items(),
            )],
            forwarding=False,
            # forwarding=False는 그룹 안의 설정을 비운다. 카메라 인자는 rs_launch.py의 이름으로
            # 바꿔 그룹에 넣는다 (비우기 전에 계산됨)
            launch_configurations={
                'initial_reset': LaunchConfiguration('initial_reset'),
                'enable_color': LaunchConfiguration('color'),
                'depth_module.depth_profile': LaunchConfiguration('depth_profile'),
                'rgb_camera.color_profile': LaunchConfiguration('color_profile'),
                'enable_depth': LaunchConfiguration('depth'),
                'enable_infra1': LaunchConfiguration('infra'),
                'enable_infra2': LaunchConfiguration('infra'),
                'depth_module.infra_profile': LaunchConfiguration('infra_profile'),
                'depth_module.emitter_enabled': LaunchConfiguration('emitter'),
            },
            condition=IfCondition(LaunchConfiguration('camera')),
        ),
    ])
