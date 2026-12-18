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
        self.P = np.eye(3)*0.01 # matrice 3x3
        self.R1 = np.diag([0.01, 0.001])
        self.R2 = np.diag([0.01, 0.001, 0.01, 0.001])
        self.R3 = np.diag([0.01, 0.001, 0.01, 0.001, 0.01, 0.001])
        # Bruit
        self.Q = np.eye(3)*0.01
        self.I = np.eye(3)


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

        # Un message recu
        if self.tag_recept == True :

            # Nombre de tags actifs
            nb_tag = self.nb_tags()

            if nb_tag == 1 :

                # On recupere la position du bon tag
                x, y = self.pos_tag(self.tag.values[0])
                dx = x - self.X[0, 0]
                dy = y - self.X[1, 0]
                d = sqrt(dx**2 + dy**2)

                h = np.array([[d],[atan2(dy,dx)-theta]])

                Z = np.array([[self.tag.values[1]],[self.tag.values[2]]])
                H = np.array([[-dx/d, -dy/d, 0], [dy/(d**2), -dx/(d**2), -1]])

                K = self.P @ H.T @ pinv(H @ self.P @ H.T + self.R1)
                y = Z - h
                y[1, 0] = self.norm_angle(y[1, 0]) # Normalisation angle
                self.X = self.X + K @ y
                self.P = (self.I - K @ H) @ self.P

            elif nb_tag == 2 :
            
                # On recupere la position du premier tag
                x1, y1 = self.pos_tag(self.tag.values[0])
                dx1 = x1 - self.X[0, 0]
                dy1 = y1 - self.X[1, 0]
                d1 = sqrt(dx1**2 + dy1**2)

                # On recupere la position du deuxieme tag
                x2, y2 = self.pos_tag(self.tag.values[3])
                dx2 = x2 - self.X[0, 0]
                dy2 = y2 - self.X[1, 0]
                d2 = sqrt(dx2**2 + dy2**2)

                h = np.array([[d1],[atan2(dy1,dx1)-theta],[d2],[atan2(dy2,dx2)-theta]])

                Z = np.array([[self.tag.values[1]],[self.tag.values[2]],[self.tag.values[4]],[self.tag.values[5]]])
                H = np.array([[-dx1/d1, -dy1/d1, 0], [dy1/(d1**2), -dx1/(d1**2), -1], [-dx2/d2, -dy2/d2, 0], [dy2/(d2**2), -dx2/(d2**2), -1]])

                K = self.P @ H.T @ pinv(H @ self.P @ H.T + self.R2)
                y = Z - h
                y[1, 0] = self.norm_angle(y[1, 0])
                y[3, 0] = self.norm_angle(y[3, 0])
                self.X = self.X + K @ y
                self.P = (self.I - K @ H) @ self.P

            elif nb_tag == 3 :
                        
                # On recupere la position du premier tag
                x1, y1 = self.pos_tag(self.tag.values[0])
                dx1 = x1 - self.X[0, 0]
                dy1 = y1 - self.X[1, 0]
                d1 = sqrt(dx1**2 + dy1**2)

                # On recupere la position du deuxieme tag
                x2, y2 = self.pos_tag(self.tag.values[3])
                dx2 = x2 - self.X[0, 0]
                dy2 = y2 - self.X[1, 0]
                d2 = sqrt(dx2**2 + dy2**2)

                # On recupere la position du troisieme tag
                x3, y3 = self.pos_tag(self.tag.values[6])
                dx3 = x3 - self.X[0, 0]
                dy3 = y3 - self.X[1, 0]
                d3 = sqrt(dx3**2 + dy3**2)

                h = np.array([[d1],[atan2(dy1,dx1)-theta],[d2],[atan2(dy2,dx2)-theta], [d3],[atan2(dy3,dx3)-theta]])

                Z = np.array([[self.tag.values[1]],[self.tag.values[2]],[self.tag.values[4]],[self.tag.values[5]], [self.tag.values[7]],[self.tag.values[8]]])
                H = np.array([[-dx1/d1, -dy1/d1, 0], [dy1/(d1**2), -dx1/(d1**2), -1], [-dx2/d2, -dy2/d2, 0], [dy2/(d2**2), -dx2/(d2**2), -1], [-dx3/d3, -dy3/d3, 0], [dy3/(d3**2), -dx3/(d3**2), -1]])

                K = self.P @ H.T @ pinv(H @ self.P @ H.T + self.R3)
                y = Z - h
                y[1, 0] = self.norm_angle(y[1, 0])
                y[3, 0] = self.norm_angle(y[3, 0])
                y[5, 0] = self.norm_angle(y[5, 0])
                self.X = self.X + K @ y
                self.P = (self.I - K @ H) @ self.P

            self.tag_recept = False

        # Envoie X et Y estimes
        self.estim.pose.pose.position.x = self.X[0, 0]
        self.estim.pose.pose.position.y = self.X[1, 0]
        self.estim.pose.pose.orientation.z = np.sin(self.X[2, 0] / 2.0)
        self.estim.pose.pose.orientation.w = np.cos(self.X[2, 0] / 2.0)

        self.pub_estim.publish(self.estim)


    def nb_tags(self) :
        # Nombre d'infos recues
        if (self.tag.values[0] != 0 and self.tag.values[3] != 0 and self.tag.values[6] != 0) :
            return 3
        elif (self.tag.values[0] != 0 and self.tag.values[3] != 0) :
            return 2
        elif (self.tag.values[0] != 0) :
            return 1
        else :
            return 0

    def pos_tag(self, tag_id) :
        if (tag_id == 1) :
            x = 8.0
            y = 1.0
            return x,y
        elif (tag_id == 2) :
            x = 16.0
            y = 1.0
            return x,y
        elif (tag_id == 3) :
            x = 4.0
            y = 0.0
            return x,y
        elif (tag_id == 5) :
            x = 8.0
            y = 4.0
            return x,y
        elif (tag_id == 7) :
            x = -3.0
            y = 8.0
            return x,y
        else : # Ne devrait pas arriver
            return None

    # Normalisation angle
    def norm_angle(self, a):
        return atan2(np.sin(a), np.cos(a))

        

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


