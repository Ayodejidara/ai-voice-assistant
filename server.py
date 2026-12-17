import socket
import os
import queue
import threading
import struct

import azure.cognitiveservices.speech as speechsdk
from openai import OpenAI, APIError
from dotenv import load_dotenv

load_dotenv()

AZURE_KEY = os.getenv('AZURE_SPEECH_KEY')
AZURE_REGION = os.getenv('AZURE_SPEECH_REGION')

LLM_API_KEY = os.getenv('LLM_API_KEY')
LLM_BASE_URL = os.getenv('LLM_BASE_URL')
LLM_MODEL = os.getenv('LLM_MODEL')

if not all([AZURE_KEY, AZURE_REGION]):
    raise RuntimeError('Missing Azure credentials.')

if not all([LLM_API_KEY, LLM_BASE_URL, LLM_MODEL]):
    raise RuntimeError('Missing Groq credentials.')


# Groq client
llm_client = OpenAI(
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL,
    timeout=30.0,
    max_retries=2
)

SYSTEM_PROMPT = (
    "You are a helpful voice assistant. "
    "Respond naturally and conversationally. "
    "Keep answers concise because they will be spoken aloud."
)

# Stores previous conversation messages.
conversation_history = []

# Holds recognised speech waiting to be processed.
text_queue = queue.Queue()

# Azure speech configuration
speech_config = speechsdk.SpeechConfig(subscription=AZURE_KEY, region=AZURE_REGION)
speech_config.speech_recognition_language = 'en-US'

audio_format = speechsdk.audio.AudioStreamFormat(
    samples_per_second=16000, bits_per_sample=16, channels=1
)

# A "push" stream is a pipe: you write bytes in, Azure reads audio out
push_stream = speechsdk.audio.PushAudioInputStream(stream_format=audio_format)
audio_config = speechsdk.audio.AudioConfig(stream=push_stream)

recognizer = speechsdk.SpeechRecognizer(
    speech_config=speech_config, audio_config=audio_config
)

# Configure Azure Text-to-Speech
speech_config.speech_synthesis_voice_name = "en-US-JennyNeural"

speech_config.set_speech_synthesis_output_format(
    speechsdk.SpeechSynthesisOutputFormat.Riff16Khz16BitMonoPcm
)

tts = speechsdk.SpeechSynthesizer(
    speech_config=speech_config,
    audio_config=None
)

def on_speech_recognized(event):
    if event.result.reason == speechsdk.ResultReason.RecognizedSpeech:
        recognized_text = event.result.text.strip()
        if recognized_text:
            print("\nUSER:", recognized_text)
            
            # Put recognised text in the queue.
            # The LLM worker will process it.
            text_queue.put(recognized_text)
            
recognizer.recognized.connect(on_speech_recognized)

def text_to_speech(text):

    result = tts.speak_text_async(text).get()

    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return result.audio_data

    raise RuntimeError("Azure Text-to-Speech failed.")

# Groq processing function
def ask_groq(user_text):

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT}
    ] + conversation_history + [
        {"role": "user", "content": user_text}
    ]

    response = llm_client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0.7,
        max_tokens=300
    )

    answer = response.choices[0].message.content

    if not answer:
        raise ValueError("Groq returned an empty response.")

    answer = answer.strip()

    # Save the exchange only after a successful response.
    conversation_history.extend([
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": answer}
    ])

    # Keep the most recent 10 messages (5 exchanges).
    del conversation_history[:-10]

    return answer

# LLM worker
def llm_worker(client_socket):

    print("LLM worker started.")

    while True:

        user_text = text_queue.get()

        try:

            if user_text is None:
                break

            print("Sending text to Groq...")

            answer = ask_groq(user_text)

            print("AI:", answer)

            # Convert Groq's text response into audio
            audio_bytes = text_to_speech(answer)

            print("Sending AI voice response to client...")

            # Send audio length first (4 bytes)
            audio_header = struct.pack("!I", len(audio_bytes))

            client_socket.sendall(audio_header + audio_bytes)

            print("Audio response sent.")

        except APIError as error:
            print("Groq API error:", error)

        except Exception as error:
            print("Processing error:", error)

        finally:
            text_queue.task_done()

    print("LLM worker stopped.")

# TCP server
HOST = '0.0.0.0'
PORT = 5000

def start_server():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind((HOST, PORT))
    server.listen(1)
    print(f"TCP server listening on port {PORT}...")
    
    client_socket, client_address = server.accept()
    print("Client connected:", client_address)
    
    # Start the Groq processing thread
    worker = threading.Thread(
        target=llm_worker,
        args=(client_socket,)
    )

    worker.start()
    
    recognizer.start_continuous_recognition_async().get()
    print("Listening for incoming audio...")

    try:
        while True:
            audio_data = client_socket.recv(4096)
            if not audio_data:          #empty bytes = client closed its side
                break
            push_stream.write(audio_data) 
    except (ConnectionError, OSError) as error:
        print("Connection error:", error)
    finally:
        push_stream.close()                       
        recognizer.stop_continuous_recognition_async().get()
        client_socket.close()
        text_queue.put(None)
        worker.join()
        server.close()
        print("Server stopped.")


if __name__ == "__main__":
    start_server()