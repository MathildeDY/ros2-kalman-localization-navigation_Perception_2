#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image,CameraInfo,ChannelFloat32 # Image is the message type
from geometry_msgs.msg import Twist,Pose2D
from nav_msgs.msg import Odometry
import numpy as np
from math import sqrt,asin,atan2
import matplotlib.pyplot as plt
from numpy.linalg import pinv

def euler_from_quaternion(q):
        """
        Convert a quaternion into euler angles (roll, pitch, yaw)
        roll is rotation around self.X in radians (counterclockwise)
        pitch is rotation around y in radians (counterclockwise)
        yaw is rotation around z in radians (counterclockwise)
        """
        t0 = +2.0 * (q.w * q.x + q.y * q.z)
        t1 = +1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        roll_x = atan2(t0, t1)
     
        t2 = +2.0 * (q.w * q.y - q.z * q.x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch_y = asin(t2)
     
        t3 = +2.0 * (q.w * q.z + q.x * q.y)
        t4 = +1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw_z = atan2(t3, t4)
     
        return roll_x, pitch_y, yaw_z # in radians


class Kalman(Node):

    def __init__(self):

        super().__init__('Kalman')
        self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        # use_sim_time = self.get_parameter('use_sim_time').value
        # self.get_logger().info(f"use_sim_time: {use_sim_time}")

        self.get_logger().info("Kalman start")                   

        self.sub_odom = self.create_subscription(Odometry, '/odom', self.cb_odom, 1)
        self.sub_tag = self.create_subscription(ChannelFloat32,"/tag",self.cb_tag,1)
        self.pub_cmd_vel =self.create_publisher(Twist,"/cmd_vel",1)
        self.pub_estim=self.create_publisher(Odometry,"/odom_estim",1)

        self.dt=0.1

        self.timer=self.create_timer(self.dt, self.commande)
        self.timer=self.create_timer(self.dt, self.fct_kalman)
        
        self.sim_time=0.0
        self.cmd=Twist()
        self.t=0.0
        self.cmd.linear.x=0.0

        self.tag_recept=False
        self.tag=ChannelFloat32()
        self.tag.values= [0.0,0.0,0.0,0.0,0.0,0.0]
        self.position=Pose2D()
        self.odom=Odometry()
        self.estim=Odometry()

        self.X = np.array([[0.0], [0.0], [0.0]])

        # Incertitude initiale sur [position, vitesse]
        self.P = np.array([[0.01, 0.0, 0.0],[0.0, 0.01, 0.0],[0.0,0.0,0.01]])
        self.R = np.array([[0.1, 0.0],[0.0, 0.1]])
        # Bruit
        self.Q = np.array([[0.01, 0.0, 0.0],[0.0, 0.01, 0.0],[0.0, 0.0, 0.01]])
        self.I = np.eye(3)

        self.Xtag1 = np.array([[8.0], [0.0], [0.0]])


    #envoie une commande toutes les 50ms
    def commande(self):
        # self.get_logger().info("cmd") 
        self.t=self.t+self.dt
        # if self.t>0.5:
        #     self.cmd.linear.x=0.5
        # if self.t>10.0:
        #     self.cmd.linear.x=0.0
        #     # self.angular.z=1.0
        # self.pub_cmd_vel.publish(self.cmd)
        

    def fct_kalman(self):
        v_k = self.odom.twist.twist.linear.x
        w_k = self.odom.twist.twist.angular.z

        theta = self.X[2, 0]

        # Fonction non-linéaire g(self.X, u)
        self.X = np.array([
            [self.X[0, 0] + v_k * self.dt * np.cos(theta)],
            [self.X[1, 0] + v_k * self.dt * np.sin(theta)],
            [self.X[2, 0] + w_k * self.dt]
        ])
    
        # Jacobienne G
        G = np.array([
            [1, 0, -v_k * self.dt * np.sin(theta)],
            [0, 1,  v_k * self.dt * np.cos(theta)],
            [0, 0,  1]
        ])

        theta = self.X[2, 0] # Actualisation theta après prédiction
 
        # Propagation incertitude
        self.P = G @ self.P @ G.T + self.Q

        if self.tag_recept == True :
            dx = self.Xtag1[0, 0] - self.X[0, 0]
            dy = self.Xtag1[1, 0] - self.X[1, 0]
            q = dx**2 + dy**2
            d = sqrt(q)

            h = np.array([[d],[atan2(dy,dx)-theta]])

            Z = np.array([[self.tag.values[1]],[self.tag.values[2]]])
            H = np.array([[-dx/d, -dy/d, 0], [dy/q, -dx/q, -1]])

            K = self.P @ H.T @ pinv(H @ self.P @ H.T + self.R)
            self.X = self.X + K @ (Z - h)
            self.P = (self.I - K @ H) @ self.P

            self.tag_recept = False

        # Envoie X et Y estimes
        self.estim.pose.pose.position.x = self.X[0, 0]
        self.estim.pose.pose.position.y = self.X[1, 0]

        self.pub_estim.publish(self.estim)


    # récupération des informations de tag
    # dans self.tag.values on trouve [tag_id,dist,angle,tag_id2,dist2,angle2,0,0,0]
    def cb_tag(self, msg):
        self.tag=msg
        self.tag_recept=True


    #récupération de la vitesse du robot par le module odometry

    def cb_odom(self,msg):

        self.odom.twist.twist.linear.x=msg.twist.twist.linear.x
        self.odom.twist.twist.angular.z=msg.twist.twist.angular.z

        
        # gazebo pas a pas
        # ros2 service call /step_world gazebo_msgs/srv/StepWorld "{num_steps: 1}"

        




def main(args=None):
    rclpy.init(args=args)
    node=Kalman()
    # node.set_parameters('use_sim_time', True)
    
    rclpy.spin(node)
    rclpy.shutdown()

if __name__== "__main__":
    main()


