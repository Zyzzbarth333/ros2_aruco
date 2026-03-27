"""
This node locates Aruco AR markers in images and publishes their ids and poses.

Subscriptions:
   /camera/image_raw (sensor_msgs.msg.Image)
   /camera/camera_info (sensor_msgs.msg.CameraInfo)
   /camera/camera_info (sensor_msgs.msg.CameraInfo)

Published Topics:
    /aruco_poses (geometry_msgs.msg.PoseArray)
       Pose of all detected markers (suitable for rviz visualization)

    /aruco_markers (ros2_aruco_interfaces.msg.ArucoMarkers)
       Provides an array of all poses along with the corresponding
       marker ids.

Parameters:
    marker_size - size of the markers in meters (default .0625)
    aruco_dictionary_id - dictionary that was used to generate markers
                          (default DICT_5X5_250)
    image_topic - image topic to subscribe to (default /camera/image_raw)
    camera_info_topic - camera info topic to subscribe to
                         (default /camera/camera_info)

Author: Nathan Sprague
Version: 10/26/2020

"""

import os
import rclpy
import rclpy.node
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
import numpy as np
import cv2
import tf_transformations
from sensor_msgs.msg import CameraInfo
from sensor_msgs.msg import Image, CompressedImage
from geometry_msgs.msg import PoseArray, Pose
from ros2_aruco_interfaces.msg import ArucoMarkers
from rcl_interfaces.msg import ParameterDescriptor, ParameterType


class ArucoNode(rclpy.node.Node):
    def __init__(self):
        super().__init__("aruco_node")
        self._detect_count = 0

        # Declare and read parameters
        self.declare_parameter(
            name="marker_size",
            value=0.0625,
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_DOUBLE,
                description="Size of the markers in meters.",
            ),
        )

        self.declare_parameter(
            name="aruco_dictionary_id",
            value="DICT_5X5_250",
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Dictionary that was used to generate markers.",
            ),
        )

        self.declare_parameter(
            name="image_topic",
            value="/camera/image_raw",
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Image topic to subscribe to.",
            ),
        )

        self.declare_parameter(
            name="camera_info_topic",
            value="/camera/camera_info",
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Camera info topic to subscribe to.",
            ),
        )

        self.declare_parameter(
            name="camera_frame",
            value="",
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Camera optical frame to use.",
            ),
        )

        self.declare_parameter(
            name="snapshot_dir",
            value="/ros2_ws/aruco_captures",
            descriptor=ParameterDescriptor(
                type=ParameterType.PARAMETER_STRING,
                description="Directory to save annotated frames on detection.",
            ),
        )

        self.marker_size = (
            self.get_parameter("marker_size").get_parameter_value().double_value
        )
        self.get_logger().info(f"Marker size: {self.marker_size}")

        dictionary_id_name = (
            self.get_parameter("aruco_dictionary_id").get_parameter_value().string_value
        )
        self.get_logger().info(f"Marker type: {dictionary_id_name}")

        image_topic = (
            self.get_parameter("image_topic").get_parameter_value().string_value
        )
        self.get_logger().info(f"Image topic: {image_topic}")

        info_topic = (
            self.get_parameter("camera_info_topic").get_parameter_value().string_value
        )
        self.get_logger().info(f"Image info topic: {info_topic}")

        self.camera_frame = (
            self.get_parameter("camera_frame").get_parameter_value().string_value
        )

        # Make sure we have a valid dictionary id:
        try:
            dictionary_id = cv2.aruco.__getattribute__(dictionary_id_name)
            if type(dictionary_id) != type(cv2.aruco.DICT_5X5_100):
                raise AttributeError
        except AttributeError:
            self.get_logger().error(
                "bad aruco_dictionary_id: {}".format(dictionary_id_name)
            )
            options = "\n".join([s for s in dir(cv2.aruco) if s.startswith("DICT")])
            self.get_logger().error("valid options: {}".format(options))

        # Set up subscriptions
        self.info_sub = self.create_subscription(
            CameraInfo, info_topic, self.info_callback, qos_profile_sensor_data
        )

        # Subscribe to regular Image topic (not compressed)
        self.create_subscription(
            Image, image_topic, self.image_callback, qos_profile_sensor_data
        )

        # Set up publishers — use sensor QoS (best-effort) for image/pose streams
        self.poses_pub = self.create_publisher(PoseArray, "aruco_poses", qos_profile_sensor_data)
        self.markers_pub = self.create_publisher(ArucoMarkers, "aruco_markers", qos_profile_sensor_data)
        self.debug_image_pub = self.create_publisher(Image, "aruco_debug_image", qos_profile_sensor_data)

        # Set up fields for camera parameters
        self.info_msg = None
        self.intrinsic_mat = None
        self.distortion = None

        # OpenCV ArUco setup - compatible with both old and new API
        self.aruco_dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)

        # Check for new vs old OpenCV ArUco API
        if hasattr(cv2.aruco, 'DetectorParameters'):
            # OpenCV 4.7+ API
            self.aruco_parameters = cv2.aruco.DetectorParameters()
            self.detector = cv2.aruco.ArucoDetector(self.aruco_dictionary, self.aruco_parameters)
            self.use_new_api = True
        else:
            # Older OpenCV API
            self.aruco_parameters = cv2.aruco.DetectorParameters_create()
            self.detector = None
            self.use_new_api = False

        self.bridge = CvBridge()

        # Snapshot-on-detect setup
        self._snapshot_dir = (
            self.get_parameter("snapshot_dir").get_parameter_value().string_value
        )
        if self._snapshot_dir:
            os.makedirs(self._snapshot_dir, exist_ok=True)
            self.get_logger().info(f"Snapshots will be saved to: {self._snapshot_dir}")
        self._snapshot_count = 0

    def info_callback(self, info_msg):
        self.info_msg = info_msg
        self.intrinsic_mat = np.reshape(np.array(self.info_msg.k), (3, 3))
        self.distortion = np.array(self.info_msg.d)
        # Assume that camera parameters will remain the same...
        self.destroy_subscription(self.info_sub)

    def image_callback(self, img_msg: Image):
        if self.info_msg is None:
            self.get_logger().warn("No camera info has been received!")
            return

        # Convert ROS Image to OpenCV
        cv_image = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding="mono8")
        cv_color = cv2.cvtColor(cv_image, cv2.COLOR_GRAY2BGR)

        markers = ArucoMarkers()
        pose_array = PoseArray()
        if self.camera_frame == "":
            markers.header.frame_id = self.info_msg.header.frame_id
            pose_array.header.frame_id = self.info_msg.header.frame_id
        else:
            markers.header.frame_id = self.camera_frame
            pose_array.header.frame_id = self.camera_frame

        markers.header.stamp = img_msg.header.stamp
        pose_array.header.stamp = img_msg.header.stamp

        # Detect markers - use appropriate API based on OpenCV version
        if self.use_new_api:
            corners, marker_ids, rejected = self.detector.detectMarkers(cv_image)
        else:
            corners, marker_ids, rejected = cv2.aruco.detectMarkers(
                cv_image, self.aruco_dictionary, parameters=self.aruco_parameters
            )
        
        if marker_ids is not None:
            s = self.marker_size
            obj_pts = np.array([[-s/2, s/2, 0], [s/2, s/2, 0],
                                [s/2, -s/2, 0], [-s/2, -s/2, 0]], dtype=np.float32)
            rvecs = []
            tvecs = []
            for corner in corners:
                _, rvec, tvec = cv2.solvePnP(
                    obj_pts, corner[0], self.intrinsic_mat, self.distortion,
                    False, cv2.SOLVEPNP_IPPE_SQUARE)
                rvecs.append(rvec.reshape(1, 3))
                tvecs.append(tvec.reshape(1, 3))

            for i, marker_id in enumerate(marker_ids):
                pose = Pose()
                pose.position.x = tvecs[i][0][0]
                pose.position.y = tvecs[i][0][1]
                pose.position.z = tvecs[i][0][2]

                rot_matrix = np.eye(4)
                rot_matrix[0:3, 0:3] = cv2.Rodrigues(np.array(rvecs[i][0]))[0]
                quat = tf_transformations.quaternion_from_matrix(rot_matrix)

                pose.orientation.x = quat[0]
                pose.orientation.y = quat[1]
                pose.orientation.z = quat[2]
                pose.orientation.w = quat[3]

                pose_array.poses.append(pose)
                markers.poses.append(pose)
                markers.marker_ids.append(marker_id[0])

            self.poses_pub.publish(pose_array)
            self.markers_pub.publish(markers)

            self._detect_count += 1
            if self._detect_count % 10 == 1:
                for i, mid in enumerate(marker_ids):
                    d = np.linalg.norm(tvecs[i][0])
                    x, y, z = tvecs[i][0]
                    self.get_logger().info(
                        f'ID:{mid[0]}  dist:{d:.2f}m  xyz:({x:.3f}, {y:.3f}, {z:.3f})'
                    )

            # Draw detections on debug image
            cv2.aruco.drawDetectedMarkers(cv_color, corners, marker_ids)
            for i in range(len(marker_ids)):
                cv2.drawFrameAxes(
                    cv_color, self.intrinsic_mat, self.distortion,
                    rvecs[i], tvecs[i], self.marker_size * 0.5
                )
                # Label with ID and distance
                c = corners[i][0]
                cx, cy = int(c[:, 0].mean()), int(c[:, 1].min()) - 10
                dist = np.linalg.norm(tvecs[i][0])
                cv2.putText(
                    cv_color, f"ID:{marker_ids[i][0]} d:{dist:.2f}m",
                    (cx - 60, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 2,
                )

            # Save snapshot of annotated frame
            if self._snapshot_dir:
                stamp = img_msg.header.stamp
                ids_str = '_'.join(str(m[0]) for m in marker_ids)
                fname = f'{stamp.sec}_{stamp.nanosec:09d}_ids{ids_str}.jpg'
                path = os.path.join(self._snapshot_dir, fname)
                cv2.imwrite(path, cv_color)
                self._snapshot_count += 1
                if self._snapshot_count % 10 == 1:
                    self.get_logger().info(
                        f'Snapshot #{self._snapshot_count} saved: {fname}')

        # Always publish debug image (with or without detections)
        debug_msg = self.bridge.cv2_to_imgmsg(cv_color, encoding="bgr8")
        debug_msg.header = img_msg.header
        self.debug_image_pub.publish(debug_msg)


def main():
    rclpy.init()
    node = ArucoNode()
    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()