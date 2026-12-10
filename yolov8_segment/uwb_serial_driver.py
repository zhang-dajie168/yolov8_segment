#!/usr/bin/env python3
import serial
import struct
import threading
import time
import rclpy

class UWBSerialDriver:
    def __init__(self, port, baudrate=115200, logger=None):
        self.port = port
        self.baudrate = baudrate
        self.logger = logger
        
        # 线程安全的数据缓存
        self.data_lock = threading.Lock()
        self.data = {'dist': 0.0, 'angle': 0.0, 'conf': 0, 'valid': False, 'timestamp': 0.0}
        
        self.is_running = True
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()

    def _log_info(self, msg):
        if self.logger:
            self.logger.info(msg)
            
    def _log_error(self, msg):
        if self.logger:
            self.logger.error(msg)

    def _reader_loop(self):
        try:
            ser = serial.Serial(self.port, self.baudrate, timeout=0.1)
            self._log_info(f"UWB串口已打开: {self.port}")
        except Exception as e:
            self._log_error(f"UWB串口打开失败: {e}")
            return

        buffer = bytearray()
        while self.is_running and rclpy.ok():
            try:
                data = ser.read(ser.in_waiting or 1)
                if data:
                    buffer.extend(data)
                    while len(buffer) >= 4:
                        if buffer[0] == 0x55 and buffer[1] == 0xAA:
                            msg_len = buffer[3] << 8 | buffer[2]
                            if len(buffer) >= msg_len + 5:
                                frame = buffer[:msg_len + 5]
                                buffer = buffer[msg_len + 5:]
                                
                                # 只处理类型为 0xC5 的融合定位帧
                                if frame[4] == 0xC5:
                                    payload = frame[5:-2]
                                    if len(payload) >= 22:
                                        try:
                                            # 解析 float 距离和角度 (偏移量 14 和 18)
                                            dist, angle = struct.unpack('<ff', payload[14:22])
                                            # 置信度位置 (偏移 26)
                                            conf = payload[26] if len(payload) > 26 else 100
                                            
                                            with self.data_lock:
                                                self.data = {
                                                    'dist': dist, 'angle': angle, 
                                                    'conf': conf, 'valid': True, 
                                                    'timestamp': time.time()
                                                }
                                        except Exception as e:
                                            pass
                            else:
                                break
                        else:
                            buffer.pop(0)
            except Exception as e:
                self._log_error(f"UWB 读取异常: {e}")
                time.sleep(0.1)

    def get_latest_data(self):
        """外部调用接口，获取最新一帧有效数据"""
        with self.data_lock:
            return self.data.copy()

    def stop(self):
        self.is_running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
