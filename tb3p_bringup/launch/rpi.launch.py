"""
RPi(로봇 하드웨어 드라이버)를 실행한다.

turtlebot3_bringup의 robot.launch.py에서 robot_state_publisher만 뺀 것이다.
로봇 모양(URDF)과 TF는 Jetson이 tb3p URDF 하나로 발행한다(jetson.launch.py).
TurtleBot3 기본 URDF까지 함께 돌면 base_link, base_scan 등이 두 곳에서 발행되어 TF가 꼬인다.

실행하는 것
- turtlebot3_node: OpenCR (바퀴, /imu, /battery_state, /joint_states), /odom (diff_drive_controller)
- LiDAR 드라이버: 환경 변수 LDS_MODEL로 고름 (우리 로봇은 LDS-03 = coin_d4_driver)

사용: ros2 launch tb3p_bringup rpi.launch.py
      바퀴 캘리브레이션 결과를 쓸 때는 tb3_param_file:=<wheels 값을 고친 burger.yaml 사본>
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace

# LDS 모델 -> (드라이버 패키지, launch 파일) : turtlebot3_bringup robot.launch.py와 같은 대응
LIDAR_LAUNCH = {
    'LDS-01': ('hls_lfcd_lds_driver', 'hlds_laser.launch.py'),
    'LDS-02': ('ld08_driver', 'ld08.launch.py'),
    'LDS-03': ('coin_d4_driver', 'single_lidar_node.launch.py'),
}


def generate_launch_description():
    model = os.environ.get('TURTLEBOT3_MODEL', 'burger')
    lds_model = os.environ.get('LDS_MODEL', 'LDS-03')
    if lds_model not in LIDAR_LAUNCH:
        raise RuntimeError(f'LDS_MODEL={lds_model}: {sorted(LIDAR_LAUNCH)} 중 하나여야 한다')
    lidar_pkg, lidar_launch = LIDAR_LAUNCH[lds_model]

    default_param = os.path.join(
        get_package_share_directory('turtlebot3_bringup'), 'param', model + '.yaml')

    namespace = LaunchConfiguration('namespace')

    return LaunchDescription([
        # turtlebot3_node는 'namespace' 파라미터를 기본값 없이 선언한다.
        # 값을 안 주면 시작하자마자 죽는다 (공식 robot.launch.py와 같이 '' 를 넘긴다).
        DeclareLaunchArgument('namespace', default_value='',
                              description='노드 네임스페이스 (로봇 한 대면 비워 둔다)'),
        DeclareLaunchArgument('usb_port', default_value='/dev/ttyACM0',
                              description='OpenCR가 연결된 포트'),
        DeclareLaunchArgument('lidar_port', default_value='/dev/ttyUSB0',
                              description='LiDAR(USB2LDS)가 연결된 포트'),
        DeclareLaunchArgument('tb3_param_file', default_value=default_param,
                              description='turtlebot3_node 파라미터 (바퀴 반지름, 간격 등)'),

        PushRosNamespace(namespace),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory(lidar_pkg), 'launch', lidar_launch)),
            launch_arguments={'port': LaunchConfiguration('lidar_port'),
                              'frame_id': 'base_scan',
                              'namespace': namespace}.items(),
        ),

        Node(
            package='turtlebot3_node',
            executable='turtlebot3_ros',
            parameters=[LaunchConfiguration('tb3_param_file'),
                        {'namespace': namespace}],
            arguments=['-i', LaunchConfiguration('usb_port')],
            output='screen',
        ),
    ])
