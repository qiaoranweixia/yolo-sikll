import argparse
import threading
import queue
import cv2
from ultralytics import YOLO


class AsyncVideoStream:
    """
    异步多线程视频读取，防止网络视频流阻塞推理主线程
    """

    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.q = queue.Queue(maxsize=4)
        self.stopped = False

    def start(self):
        t = threading.Thread(target=self._read_loop, args=())
        t.daemon = True
        t.start()
        return self

    def _read_loop(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.stopped = True
                break
            if not self.q.full():
                self.q.put(frame)
            else:
                # 若队列积压，强行剔除陈旧帧，保障实时度
                try:
                    self.q.get_nowait()
                    self.q.put(frame)
                except queue.Empty:
                    pass

    def read(self):
        return self.q.get() if not self.q.empty() else None

    def stop(self):
        self.stopped = True
        self.cap.release()


def launch_inference(weights, source):
    print(f"正在加载 YOLO 权重文件: {weights}")
    model = YOLO(weights)

    # 判断是否为系统摄像头索引
    if source.isdigit():
        source_input = int(source)
    else:
        source_input = source

    stream = AsyncVideoStream(source_input).start()
    print("主推理循环就绪。按键盘上的 'q' 键可安全退出。")

    while not stream.stopped:
        frame = stream.read()
        if frame is None:
            continue

        # 执行高效前向传播计算
        results = model(frame, verbose=False)

        # 将绘制完预测框的图像帧渲染出来
        annotated_frame = results[0].plot()

        cv2.imshow("Real-Time Inference", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    stream.stop()
    cv2.destroyAllWindows()
    print("推理流程已终止。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="模型实时/多线程视频流推理部署")
    parser.add_argument("--weights", required=True, help="已训练好的 best.pt 权重文件路径")
    parser.add_argument("--source", default="0", help="视频路径、网络流 RTSP 地址或本地摄像头 ID")
    args = parser.parse_args()

    launch_inference(args.weights, args.source)