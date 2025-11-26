#!/usr/bin/env python3
"""
LightLLM CosyVoice API Test Examples

This file demonstrates the two main interfaces:
1. inference_bistream (WebSocket streaming)
2. inference_zero_shot (HTTP REST API)

Usage:
    python test_api_examples.py
"""

import asyncio
import websockets
import requests
import json
import base64
import wave
import io
import os
import time
from typing import Optional


class CosyVoiceAPITester:
    def __init__(self, base_url: str = "http://10.119.22.9:8088", ws_url: str = "ws://localhost:8088"):
        self.base_url = base_url
        self.ws_url = ws_url
        self.session = requests.Session()
    
    def test_health_check(self):
        """Test server health"""
        print("🔍 Testing health check...")
        try:
            response = self.session.get(f"{self.base_url}/health")
            print(f"Health Status: {response.status_code} - {response.json()}")
            return response.status_code == 200
        except Exception as e:
            print(f"❌ Health check failed: {e}")
            return False
    
    def test_query_models(self):
        """Query available TTS models"""
        print("🔍 Querying available models...")
        try:
            response = self.session.get(f"{self.base_url}/query_tts_model")
            models = response.json()
            print(f"Available models: {models}")
            return models
        except Exception as e:
            print(f"❌ Query models failed: {e}")
            return None
    
    def test_inference_zero_shot_http(self, text: str, spk_id: str = "tangwei", stream: bool = False):
        """Test HTTP REST API - inference_zero_shot"""
        print(f"🔍 Testing HTTP API - Text: '{text}', Speaker: {spk_id}, Stream: {stream}")
        
        try:
            # Test with pre-configured speaker
            data = {
                'tts_text': text,
                'spk_id': spk_id,
                'stream': stream,
                'tts_model_name': 'default'
            }
            
            response = self.session.post(f"{self.base_url}/inference_zero_shot", data=data)
            audio_data = bytearray()
            if response.status_code == 200:
                if stream:
                    # Save streaming audio
                    output_file = f"output_http_stream_{int(time.time())}_new.wav"
                    for chunk in response.iter_content(chunk_size=4096):
                        audio_data.extend(chunk)
                    import numpy as np
                    import soundfile as sf
                    audio_np = np.frombuffer(audio_data, dtype=np.int16)
                    sf.write(output_file, audio_np, samplerate=24000, subtype="PCM_16")
                    print(f"✅ HTTP streaming audio saved to: {output_file}")
                else:
                    # Save non-streaming audio
                    output_file = f"output_http_{int(time.time())}.wav"
                    with open(output_file, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=1024):
                            f.write(chunk)
                    print(f"✅ HTTP audio saved to: {output_file}")
                return True
            else:
                print(f"❌ HTTP API failed: {response.status_code} - {response.text}")
                return False
                
        except Exception as e:
            print(f"❌ HTTP API test failed: {e}")
            return False
    
    def test_inference_zero_shot_with_upload(self, text: str, audio_file: str, prompt_text: str):
        """Test HTTP API with custom audio upload"""
        print(f"🔍 Testing HTTP API with custom audio upload...")
        
        try:
            if not os.path.exists(audio_file):
                print(f"❌ Audio file not found: {audio_file}")
                return False
            
            with open(audio_file, 'rb') as f:
                files = {'prompt_wav': f}
                data = {
                    'tts_text': text,
                    'prompt_text': prompt_text,
                    'stream': False,
                    'tts_model_name': 'default'
                }
                
                response = self.session.post(f"{self.base_url}/inference_zero_shot", data=data, files=files)
                
                if response.status_code == 200:
                    output_file = f"output_http_upload_{int(time.time())}.wav"
                    with open(output_file, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=1024):
                            f.write(chunk)
                    print(f"✅ HTTP upload audio saved to: {output_file}")
                    return True
                else:
                    print(f"❌ HTTP upload failed: {response.status_code} - {response.text}")
                    return False
                    
        except Exception as e:
            print(f"❌ HTTP upload test failed: {e}")
            return False
    
    async def test_inference_bistream_websocket(self, text: str, spk_id: str = "tangwei"):
        """Test WebSocket streaming API - inference_bistream"""
        print(f"🔍 Testing WebSocket API - Text: '{text}', Speaker: {spk_id}")
        
        try:
            uri = f"{self.ws_url}/inference_bistream"
            print(f"Connecting to: {uri}")
            
            async with websockets.connect(uri) as websocket:
                print("✅ WebSocket connected")
                
                # Send initialization
                init_data = {
                    "spk_id": spk_id,
                    "tts_model_name": "default"
                }
                await websocket.send(json.dumps(init_data))
                print("✅ Initialization sent")
                
                # Send text to synthesize
                text_data = {
                    "tts_text": text,
                    "finish": False
                }
                await websocket.send(json.dumps(text_data))
                print("✅ Text sent")
                
                # Send finish signal
                finish_data = {
                    "finish": True
                }
                await websocket.send(json.dumps(finish_data))
                print("✅ Finish signal sent")
                
                # Collect audio data
                audio_chunks = []
                output_file = f"output_websocket_{int(time.time())}.wav"
                
                try:
                    async for message in websocket:
                        if isinstance(message, bytes):
                            # Audio data
                            audio_chunks.append(message)
                            print(f"📦 Received audio chunk: {len(message)} bytes")
                        else:
                            # JSON response (error handling)
                            try:
                                data = json.loads(message)
                                if "error" in data:
                                    print(f"❌ Server error: {data['error']}")
                                    return False
                            except:
                                pass
                
                except websockets.exceptions.ConnectionClosed:
                    print("🔌 WebSocket connection closed")
                
                # Save audio
                if audio_chunks:
                    with open(output_file, 'wb') as f:
                        for chunk in audio_chunks:
                            f.write(chunk)
                    print(f"✅ WebSocket audio saved to: {output_file}")
                    return True
                else:
                    print("❌ No audio data received")
                    return False
                    
        except Exception as e:
            print(f"❌ WebSocket test failed: {e}")
            return False
    
    async def test_websocket_streaming_multiple_texts(self, texts: list, spk_id: str = "tangwei"):
        """Test WebSocket with multiple text chunks (streaming conversation)"""
        print(f"🔍 Testing WebSocket streaming with multiple texts...")
        
        try:
            uri = f"{self.ws_url}/inference_bistream"
            
            async with websockets.connect(uri) as websocket:
                print("✅ WebSocket connected for streaming test")
                
                # Send initialization
                init_data = {
                    "spk_id": spk_id,
                    "tts_model_name": "default"
                }
                await websocket.send(json.dumps(init_data))
                print("✅ Initialization sent")
                
                # Send multiple text chunks
                audio_chunks = []
                for i, text in enumerate(texts):
                    print(f"📝 Sending text {i+1}: '{text}'")
                    
                    text_data = {
                        "tts_text": text,
                        "finish": False
                    }
                    await websocket.send(json.dumps(text_data))
                    
                    # Wait a bit between chunks
                    await asyncio.sleep(0.5)
                
                # Send finish signal
                finish_data = {
                    "finish": True
                }
                await websocket.send(json.dumps(finish_data))
                print("✅ Finish signal sent")
                
                # Collect all audio data
                try:
                    async for message in websocket:
                        if isinstance(message, bytes):
                            audio_chunks.append(message)
                            print(f"📦 Received audio chunk: {len(message)} bytes")
                        else:
                            try:
                                data = json.loads(message)
                                if "error" in data:
                                    print(f"❌ Server error: {data['error']}")
                                    return False
                            except:
                                pass
                except websockets.exceptions.ConnectionClosed:
                    print("🔌 WebSocket connection closed")
                
                # Save combined audio
                if audio_chunks:
                    output_file = f"output_websocket_streaming_{int(time.time())}.wav"
                    with open(output_file, 'wb') as f:
                        for chunk in audio_chunks:
                            f.write(chunk)
                    print(f"✅ Streaming audio saved to: {output_file}")
                    return True
                else:
                    print("❌ No audio data received")
                    return False
                    
        except Exception as e:
            print(f"❌ WebSocket streaming test failed: {e}")
            return False
    
    def test_speaker_management(self):
        """Test speaker management endpoints"""
        print("🔍 Testing speaker management...")
        
        try:
            # List speakers
            response = self.session.get(f"{self.base_url}/spk_list")
            if response.status_code == 200:
                speakers = response.json()
                print(f"✅ Available speakers: {speakers}")
                return speakers
            else:
                print(f"❌ Failed to list speakers: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"❌ Speaker management test failed: {e}")
            return None
    
    def test_metrics(self):
        """Test metrics endpoint"""
        print("🔍 Testing metrics...")
        
        try:
            response = self.session.get(f"{self.base_url}/metrics")
            if response.status_code == 200:
                print("✅ Metrics retrieved successfully")
                print(f"Metrics content length: {len(response.text)} characters")
                return True
            else:
                print(f"❌ Failed to get metrics: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"❌ Metrics test failed: {e}")
            return False


async def main():
    """Main test function"""
    print("🚀 Starting LightLLM CosyVoice API Tests")
    print("=" * 50)
    
    # Initialize tester
    tester = CosyVoiceAPITester()
    
    # Test server health
    # if not tester.test_health_check():
    #     print("❌ Server is not healthy. Please start the server first.")
    #     return
    
    print("\n" + "=" * 50)
    
    # Test query models
    # models = tester.test_query_models()
    
    print("\n" + "=" * 50)
    
    # Test HTTP API - Non-streaming
    # print("📡 Testing HTTP API (Non-streaming)")
    # tester.test_inference_zero_shot_http(
    #     text="你好，这是HTTP API测试，使用汤唯的声音。",
    #     spk_id="tangwei",
    #     stream=False
    # )
    
    print("\n" + "=" * 50)
    texts = ["前面有个灵蕴，还有我们刚才打坐的土地庙。",
        "哇，这地图的画风好有意境！游科真的每一处都非常用心了",
        "林子里好多路可以走，不会迷路吗？",
        "来吧，蓄力！给他一个最尊重的见面礼",
        "倒地了！压起身，别让他站起来，但要注意体力条了。",
        "没事，我们记住他这一手就行了，下次就知道怎么打了。",
        "偷袭！先给他来一套猛的。屁股给他打烂！"]
    # Test HTTP API - Streaming
    print("📡 Testing HTTP API (Streaming)")
    for text in texts:
        tester.test_inference_zero_shot_http(
            text=text,
            spk_id="中文女",
            stream=True
        )
    
    # print("\n" + "=" * 50)
    
    # # Test WebSocket API
    # print("🔌 Testing WebSocket API")
    # await tester.test_inference_bistream_websocket(
    #     text="你好，这是WebSocket实时语音合成测试。",
    #     spk_id="tangwei"
    # )
    
    # print("\n" + "=" * 50)
    
    # # Test WebSocket streaming with multiple texts
    # print("🔌 Testing WebSocket Streaming (Multiple Texts)")
    # texts = [
    #     "第一段文本，",
    #     "第二段文本，",
    #     "第三段文本。"
    # ]
    # await tester.test_websocket_streaming_multiple_texts(texts, spk_id="tangwei")
    
    # print("\n" + "=" * 50)
    
    # # Test speaker management
    # print("👥 Testing Speaker Management")
    # tester.test_speaker_management()
    
    # print("\n" + "=" * 50)
    
    # # Test metrics
    # print("📊 Testing Metrics")
    # tester.test_metrics()
    
    print("\n" + "=" * 50)
    print("✅ All tests completed!")
    print("\nGenerated files:")
    print("- output_http_*.wav: HTTP API audio outputs")
    print("- output_websocket_*.wav: WebSocket API audio outputs")


def test_with_custom_audio():
    """Example of testing with custom audio upload"""
    print("\n🎵 Testing with Custom Audio Upload")
    print("=" * 50)
    
    tester = CosyVoiceAPITester()
    
    # Example: Test with custom audio file (you need to provide a real audio file)
    custom_audio_file = "path/to/your/reference_audio.wav"  # Replace with actual file
    if os.path.exists(custom_audio_file):
        tester.test_inference_zero_shot_with_upload(
            text="这是使用自定义音频的测试。",
            audio_file=custom_audio_file,
            prompt_text="这是参考音频的文本内容。"
        )
    else:
        print(f"⚠️  Custom audio file not found: {custom_audio_file}")
        print("Please provide a valid audio file path to test custom audio upload.")


if __name__ == "__main__":
    print("LightLLM CosyVoice API Test Examples")
    print("Make sure the server is running on localhost:8088")
    print("Start server with: python -m light_tts.server.api_server --model_dir /path/to/model")
    print()
    
    # Run main tests
    asyncio.run(main())
    
    # Uncomment to test with custom audio
    # test_with_custom_audio()
