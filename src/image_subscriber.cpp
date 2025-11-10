#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <opencv2/opencv.hpp>

#include <cv_bridge/cv_bridge.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <stdint.h>
// #include <stdlib.h>
#include <iostream>

#include <time.h>
#include <chrono>

#include <math.h>

#include "axi_dma_controller.h"
#include "reserved_mem.hpp"

#define DEVICE_FILENAME "/dev/reservedmemLKM"
#define LENGTH 1800000
#define LENGTH 0x007fffff // Length in bytes
#define P_START 0x70000000
#define P_OFFSET 0

#define i_P_START 0
#define i_LENGTH 1
#define i_U_BUFFER_PTR_L 2
#define i_U_BUFFER_PTR_H 3
#define UIO_DMA_N 0

class ImageSubscriber : public rclcpp::Node
{
	public:
		ImageSubscriber() : Node("image_subscriber"), dma(UIO_DMA_N, 0x10000) {
			init_dma();
			RCLCPP_INFO(this->get_logger(), "Initializing ImageSubscriber node");

			RCLCPP_INFO(this->get_logger(), "Starting camera subscription");

			camera_subscription_ = this->create_subscription<sensor_msgs::msg::Image>(
					"/image_raw",
					10,
					std::bind(&ImageSubscriber::onImageMsg, this, std::placeholders::_1)
			);


		}

	private:
		uint32_t *u_buff;
        	Reserved_Mem pmem;
        	AXIDMAController dma;
		int ret;
		rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr camera_subscription_;
		rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_img = this->create_publisher<sensor_msgs::msg::Image>("/image_inverted", 10);
		void onImageMsg(const sensor_msgs::msg::Image::SharedPtr msg) {
			RCLCPP_INFO(this->get_logger(), "Received image!");
			cv_bridge::CvImagePtr cv_ptr;
			cv::Mat img;
			cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
			img = cv_ptr->image;
			//cv::imshow("image_raw", img);
			//cv::waitKey(1);
			for(int i=0;i<img.rows;i++){
				for(int j=0; j<img.cols;j++){
					uint32_t tmp = ((uint32_t)img.at<cv::Vec3b>(i,j)[0] << 16) | ((uint32_t)img.at<cv::Vec3b>(i,j)[1] << 8) | ((uint32_t)img.at<cv::Vec3b>(i,j)[2]);
					u_buff[i*img.cols + j] = tmp;
				}
			}

           		pmem.transfer(u_buff, P_OFFSET, img.rows*img.cols*4);
			std::chrono::high_resolution_clock::time_point t_start = std::chrono::high_resolution_clock::now();
			dma.MM2SReset();
	        	dma.S2MMReset();

            		dma.MM2SHalt();
	        	dma.S2MMHalt();

            		dma.MM2SInterruptEnable();
	        	dma.S2MMInterruptEnable();

            		dma.MM2SSetSourceAddress(P_START + P_OFFSET);
            		dma.S2MMSetDestinationAddress(P_START + P_OFFSET);

            		dma.MM2SStart();
            		dma.S2MMStart();

            		dma.MM2SSetLength(img.rows*img.cols*4);
            		dma.S2MMSetLength(img.rows*img.cols*4);
            		while (!dma.MM2SIsSynced());
            		while(!dma.S2MMIsSynced()); 
	        
            		for (int i = 0; i < img.rows*img.cols; i++)
				u_buff[i] = 0;
	    	
			ret = pmem.gather(u_buff, P_OFFSET, img.rows*img.cols*4);
	        	if (ret < 0)
            			RCLCPP_INFO(this->get_logger(), "reterr");
	        
            		std::chrono::high_resolution_clock::time_point t_end = std::chrono::high_resolution_clock::now();
			std::chrono::duration<double, std::milli> elapsed = t_end - t_start;
			RCLCPP_INFO(this->get_logger(), "Transfer time %.3f ms", elapsed.count());

	    		cv::Mat invimg(img.rows, img.cols, CV_8UC3);
		
            		for(int i=0;i<img.rows;i++){
                		for(int j=0; j<img.cols;j++){
                    			invimg.at<cv::Vec3b>(i,j)[0]=(u_buff[i*img.cols+j] >> 16) & 0xff;
                    			invimg.at<cv::Vec3b>(i,j)[1]=(u_buff[i*img.cols+j] >> 8) & 0xff;
                    			invimg.at<cv::Vec3b>(i,j)[2]=u_buff[i*img.cols+j] & 0xff;
                		}
			}
			//cv::imshow("image_inverted", invimg);
            		//cv::waitKey(1);	
			sensor_msgs::msg::Image::SharedPtr out_msg = cv_bridge::CvImage(std_msgs::msg::Header(), "bgr8", invimg).toImageMsg();
			pub_img->publish(*out_msg);
		}


		
		int init_dma(){
			u_buff = (uint32_t *)malloc(LENGTH);
			if (u_buff == NULL)
				return -1;
			return 0;
		}



};

int main(int argc, char *argv[])
{
	setvbuf(stdout,NULL,_IONBF,BUFSIZ);

	rclcpp::init(argc,argv);
	rclcpp::spin(std::make_shared<ImageSubscriber>());

	rclcpp::shutdown();
	return 0;
}

