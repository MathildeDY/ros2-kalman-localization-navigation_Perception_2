
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import Image,CameraInfo,ChannelFloat32 # Image is the message type
from geometry_msgs.msg import Twist,Pose2D
from nav_msgs.msg import Odometry
import numpy as np
from math import sqrt,asin,atan2
import matplotlib.pyplot as plt

def euler_from_quaternion(q):
        """
        Convert a quaternion into euler angles (yaw)
        yaw is rotation around z in radians (counterclockwise)
        """
     
        t3 = +2.0 * (q.w * q.z + q.x * q.y)
        t4 = +1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw_z = atan2(t3, t4)
     
        return yaw_z # in radians

class Navigation(Node):

    def __init__(self):

        super().__init__('Navigation')
        self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        # use_sim_time = self.get_parameter('use_sim_time').value
        # self.get_logger().info(f"use_sim_time: {use_sim_time}")

        self.get_logger().info("Navigation start")                   

        self.sub_odom = self.create_subscription(Odometry, '/odom_estim', self.cb_odom_estim, 1)
        self.pub_cmd_vel = self.create_publisher(Twist,"/cmd_vel",1)

        self.dt=0.1

        self.timer=self.create_timer(self.dt, self.commande)

        self.x = 0.0 # Position x estimee
        self.y = 0.0 # Position y estimee
        self.theta = 0.0 # Position theta estimee
        self.estim_recept = False 

        self.missions = [(7.0,1.0),(7.0,10.0),(-2.0,10.0),(0.0,0.0)]
        self.mission_step = 0
        self.tolerance = 0.2
        self.marge = 0.2

        # Réglages du correcteur
        self.v_max = 0.5
        self.k_w = 1.2 # Gain proportionnel erreur orientation
        self.angle_max = 0.15

        self.cmd=Twist()



    #envoie une commande toutes les 100ms
    def commande(self):
        # On ne bouge pas tant que le Kalman n'a rien envoyé
        if not self.estim_recept:
            return

        x_target, y_target = self.missions[self.mission_step]

        # Distance position - point mission
        dx = x_target - self.x
        dy = y_target - self.y
        dist = sqrt(dx**2 + dy**2)

        # Prochaine mission si arrivé
        if dist < (self.tolerance + self.marge):

            self.mission_step = self.mission_step + 1
            # Recommence si tous les points ont été atteints
            if self.mission_step >= len(self.missions):
                self.mission_step = 0

        # Erreur angle
        angle_err = self.norm_angle(atan2(dy, dx) - self.theta)

        # Vitesse angulaire proportionnelle à l'erreur d'orientation
        w = self.k_w * angle_err

        v = self.v_max * dist

        # Envoi de la commande
        self.cmd.linear.x = v
        self.cmd.angular.z = w
        self.pub_cmd_vel.publish(self.cmd)


    def norm_angle(self, a):
        return atan2(np.sin(a), np.cos(a))
        

    #récupération de la position du robot apres estimation kalman
    def cb_odom_estim(self,msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        
        # Conversion du quaternion
        q = msg.pose.pose.orientation
        self.theta = euler_from_quaternion(q)

        self.estim_recept = True


        


def main(args=None):
    rclpy.init(args=args)
    node=Navigation()
    # node.set_parameters('use_sim_time', True)
    
    rclpy.spin(node)
    rclpy.shutdown()

if __name__== "__main__":
    main()


