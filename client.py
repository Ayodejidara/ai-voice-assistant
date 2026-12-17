
import socket
import struct
import threading
import queue
import io
import wave
import time

import sounddevice as sd
import numpy as np

# TCP configuration
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5000

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 1024

audio_queue = queue.Queue()
stop_event = threading.Event()


# Connect to server
client = socket.socket(
    socket.AF_INET,
    socket.SOCK_STREAM
)

client.connect((SERVER_HOST, SERVER_PORT))

print("Connected to TCP server.")

# Microphone callback
def microphone_callback(indata, frames, time_info, status):

    if status:
        print("Microphone status:", status)

    # Put captured audio into the outgoing queue.
    audio_queue.put(indata.tobytes())


# Send audio to server
def send_audio():

    try:

        while not stop_event.is_set():

            audio_data = audio_queue.get()

            if audio_data is None:
                break

            client.sendall(audio_data)

    except (ConnectionError, OSError) as error:

        print("Sending error:", error)
        stop_event.set()

# Receive exact number of bytes
def receive_exact(sock, size):

    data = bytearray()

    while len(data) < size:

        chunk = sock.recv(size - len(data))

        if not chunk:
            return None

        data.extend(chunk)

    return bytes(data)

# Receive and play audio
def receive_audio():

    try:

        while not stop_event.is_set():

            # Read the 4-byte audio length header.
            header = receive_exact(client, 4)

            if header is None:
                break

            audio_length = struct.unpack("!I", header)[0]

            # Read the complete audio response.
            audio_data = receive_exact(
                client,
                audio_length
            )

            if audio_data is None:
                break

            # Read the WAV audio in memory.
            with wave.open(io.BytesIO(audio_data), "rb") as wav:

                sample_rate = wav.getframerate()
                channels = wav.getnchannels()
                sample_width = wav.getsampwidth()

                frames = wav.readframes(wav.getnframes())

            # This prototype expects 16-bit PCM.
            if sample_width != 2:
                raise ValueError("Expected 16-bit audio.")

            samples = np.frombuffer(
                frames,
                dtype=np.int16
            )

            if channels > 1:
                samples = samples.reshape(-1, channels)

            print("\nPlaying AI response...")

            sd.play(
                samples,
                samplerate=sample_rate
            )

            sd.wait()

            print("Ready for your next question.")

    except (ConnectionError, OSError) as error:

        print("Receiving error:", error)

    finally:

        stop_event.set()

# Start the application
def start_client():

    sender = threading.Thread(
        target=send_audio,
        daemon=True
    )

    receiver = threading.Thread(
        target=receive_audio,
        daemon=True
    )

    sender.start()
    receiver.start()

    print("Microphone is active.")
    print("Start speaking to the AI assistant.")
    print("Press CTRL+C to exit.")

    try:

        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=CHANNELS,
            dtype="int16",
            blocksize=BLOCK_SIZE,
            callback=microphone_callback
        ):

            while not stop_event.is_set():
                time.sleep(0.1)

    except KeyboardInterrupt:

        print("\nStopping client...")

    except Exception as error:

        print("Microphone error:", error)

    finally:

        stop_event.set()

        audio_queue.put(None)

        sender.join(timeout=2)

        try:
            client.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

        client.close()

        receiver.join(timeout=2)

        sd.stop()

        print("Client stopped.")


if __name__ == "__main__":

    start_client()

