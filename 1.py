import requests
from mtcnn import MTCNN
import cv2
import matplotlib.pyplot as plt

def alert(webhook_url, message, image_path):
    """使用 Discord Webhook 同時發送文字與本機圖片"""
    with open(image_path, "rb") as f:
        # payload 裝文字，files 裝圖片
        payload = {"content": message}
        files = {"file": f}
        
        response = requests.post(webhook_url, data=payload, files=files)
        
    if response.status_code in [200, 204]:
        print("警告訊息與圖片已成功發送到 Discord！")
    else:
        print(f"Discord 發送失敗，回應碼: {response.status_code}, 內容: {response.text}")

# Discord Webhook 網址
discord_webhook_url = "https://ptb.discord.com/api/webhooks/1497502094226231396/3SY3ftaJisxGNQW6EPYSrVq5ex9OceY3pmdBBjepY2GpR05SrzlR8twVYGPrYblnftxI"

# 載入影片
cap = cv2.VideoCapture('跌倒.mp4')

detector = MTCNN()
face_id = 0

timestamps = []
head_heights = []
fall_times = []
prev_y = None
frame_height = None

fps = cap.get(cv2.CAP_PROP_FPS)
slow_fps = fps / 2
frame_count = 0
interval = int(fps * 0.5)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# 由於畫面有被縮放 0.5 倍，存檔尺寸也要跟著縮小
out_width = int(width * 0.5)
out_height = int(height * 0.5)

# 設定錄影編碼與輸出檔案
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('跌倒偵測.mp4', fourcc, slow_fps, (out_width, out_height))
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    time_sec = frame_count / fps

    if frame_count % interval != 0:
        continue

    if frame_height is None:
        frame_height = frame.shape[0]

    scale = 0.5
    frame = cv2.resize(frame, (0, 0), fx=scale, fy=scale)

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector.detect_faces(img_rgb)

    for i, face in enumerate(faces):
        x, y, w, h = face['box']
        keypoints = face['keypoints']

        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        for pt in keypoints.values():
            cv2.circle(frame, pt, 2, (0, 0, 255), -1)

        head_y = y + h // 2 
        timestamps.append(time_sec)
        head_heights.append(head_y)
 
        if prev_y is not None:
            diff = head_y - prev_y
            threshold = frame.shape[0] * scale * 0.1
            print(f'比較: 上一幀 y={prev_y}, 現在 y={head_y}, 差值={diff:.2f}, 門檻={threshold:.2f}')

            if diff > threshold:
                print(f'速度突升，判定跌倒! 時間: {time_sec:.2f}秒')
                fall_times.append(time_sec)
                
                # 儲存本機畫面
                img_path = f"fall_{time_sec:.2f}.jpg"
                cv2.imwrite(img_path, frame)
                
                # 發送 Discord 警告
                message = f'**警告**：小孩在 `{time_sec:.2f}` 秒跌倒了！'
                alert(discord_webhook_url, message, img_path)

        prev_y = head_y
        break
    out.write(frame)
    cv2.imshow('face capture from video', frame)

    key = cv2.waitKey(90) & 0xFF
    if key == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

plt.plot(timestamps, head_heights, marker='o')
plt.xlabel('Time(sec)')
plt.ylabel('Head Y position (pixels)')
plt.title('Baby head height over time')
plt.gca().invert_yaxis()
plt.grid(True)
plt.tight_layout()
plt.show()