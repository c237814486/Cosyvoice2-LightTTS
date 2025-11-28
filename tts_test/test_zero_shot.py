import requests
import time
import soundfile as sf
import io
import numpy as np
import os
import threading
import random

url = "http://localhost:8089/inference_zero_shot"
num = 1
# 准备要发送的文本和音频文件
prompt_wav = "D:/LeapFaith/Cosyvoice2-LightTTS/assets/prompt_audio/asaki.wav"
promot_text = "难道一直没有发现主播不太喜欢这个梗吗，然后他就一直评论一直评论，然后我就把他删了。"
all_inputs = [
    "难道一直没有发现主播很喜欢这个梗吗，然后他就一直评论一直评论，然后我就把他夸了"
]
res_list = []
os.makedirs("./outs", exist_ok=True)
def get_file(index):
    files = {
        "prompt_wav": ("sample.wav", open(prompt_wav, "rb"), "audio/wav")
    }
    inputs = random.choice(all_inputs)
    data = {
        "tts_text": inputs,
        "prompt_text": promot_text,
        "stream": True
    }
    start_time = time.time()
    chunk_time = time.time()

    response = requests.post(url, files=files, data=data, stream=True)
    sample_rate = 24000
    dtype = "int16"
        
    audio_data = bytearray()
    # for chunk in response.iter_content(chunk_size=4096):  # 分批读取
    for chunk in response.iter_content(chunk_size=4096):  # 分批读取
        # if a_time > 0.01:
        if chunk:
            print(f"Received {len(chunk)} bytes, Cost {(time.time() - chunk_time) * 1000} ms")
            
            chunk_time = time.time()
            audio_data.extend(chunk)
    cost_time = time.time() - start_time
    speech_len = len(audio_data) / 2 / 24000
    # 将字节数据转换为 NumPy 数组
    audio_np = np.frombuffer(audio_data, dtype=np.int16)

    # 输出服务器响应
    if response.status_code == 200:
        # with open("output_audio.wav", "wb") as f:
        #     f.write(response.content)
        output_wav = f"./outs/output{index}.wav"
        sf.write(output_wav, audio_np, samplerate=sample_rate, subtype="PCM_16")
        res_list.append(cost_time / speech_len)
        print(f"{inputs} saved as {output_wav}, time cost: {cost_time:.2f} s, rtf: {cost_time / speech_len}")
    else:
        print("Error:", response.status_code, response.text)

st = time.time()
for index in range(1):
    # thread = threading.Thread(target=get_file, args=(index,))
    # thread.start()
    get_file(index)
et = time.time()
print(f"Total cost: {(et - st) * 1000:.2f} s")
print(f"Average RTF: {sum(res_list) / len(res_list)}")