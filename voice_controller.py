import speech_recognition as sr
import pyttsx3
import threading
import time

class VoiceController:
    def __init__(self):
        # Initialize components gracefully
        self.recognizer = None
        self.microphone = None
        
        try:
            # Initialize speech recognition
            self.recognizer = sr.Recognizer()
            self.microphone = sr.Microphone()
        except Exception as e:
            print(f"Failed to initialize microphone/speech recognition: {e}")
        
        # List of supported commands
        self.commands = {
            'enhance': ['enhance', 'enhance image', 'apply enhancement', 'improve'],
            'toggle': ['toggle', 'toggle simulation', 'show simulation', 'compare'],
            'stats': ['statistics', 'show stats', 'display stats', 'stats'],
            'reset': ['reset', 'original', 'show original', 'back to original'],
            'save': ['save', 'save image', 'export', 'save picture'],
            'load': ['load', 'load image', 'add image', 'open image', 'open file', 'browse'],
            'preview': ['preview', 'show preview', 'main view'],
            'histogram': ['histogram', 'histograms', 'show histogram'],
            'fft': ['fft', 'fft spectrum', 'frequency spectrum', 'show fft'],
            'bitplane': ['bit plane', 'bit planes', 'beat plane', 'beat planes', 'show bit planes'],
            'edgemaps': ['edge', 'edges', 'edge map', 'edge maps', 'show edges'],
            'compress': ['compress', 'compression', 'show compression'],
            'confusion': ['confusion', 'confusion mask', 'show mask'],
            'cvd': ['cvd type', 'protanopia', 'deuteranopia', 'change cvd', 'switch cvd'],
            'camera': ['camera', 'start camera', 'stop camera', 'toggle camera', 'live view'],
            'switchcam': ['switch camera', 'switch to back', 'switch to front', 'flip camera', 'swap camera', 'back camera', 'front camera'],
            'snapshot': ['snapshot', 'take snapshot', 'capture', 'freeze frame'],
            'contrast': ['contrast', 'contrast method', 'clahe', 'equalize', 'histogram equalization', 'stretch', 'contrast stretching'],
            'intensity': ['intensity', 'intensity slice', 'intensity slicing', 'slice', 'show slicing', 'highlight range'],
            'color': ['what color', 'color name', 'identify color', 'what is this color'],
            'help': ['help', 'commands', 'what can I say', 'list commands'],
            'exit': ['exit', 'quit', 'close', 'stop']
        }
        
        # Current state (to be set by main GUI)
        self.callback = None
        self.is_listening = False
        self.listener_thread = None
        self.last_command_time = 0.0
        self.command_cooldown = 3.0
        self.tts_active = False
        
    def speak(self, text):
        """Text-to-speech output in a separate background thread with COM initialization"""
        print(f"Speaking: {text}")
        self.tts_active = True
        def _speak_bg():
            try:
                import pyttsx3
                import pythoncom
                pythoncom.CoInitialize()
                try:
                    engine = pyttsx3.init()
                    engine.setProperty('rate', 150)  # bilis ng pagsasalita
                    engine.setProperty('volume', 0.9)  # volume
                    engine.say(text)
                    engine.runAndWait()
                finally:
                    pythoncom.CoUninitialize()
            except Exception as e:
                print(f"TTS Thread Error: {e}")
            finally:
                self.tts_active = False
        
        threading.Thread(target=_speak_bg, daemon=True).start()
    
    def listen_for_command(self):
        """Listen for a single command and return the recognized command"""
        if not self.microphone or not self.recognizer:
            print("Microphone or Recognizer not initialized")
            return None, None
        try:
            with self.microphone as source:
                print("Listening...")
                try:
                    audio = self.recognizer.listen(source, timeout=5, phrase_time_limit=3)
                    text = self.recognizer.recognize_google(audio).lower()
                    print(f"Recognized: {text}")
                    
                    # Match command
                    for cmd, keywords in self.commands.items():
                        for kw in keywords:
                            if kw in text:
                                return cmd, text
                    return None, text
                except sr.WaitTimeoutError:
                    print("No speech detected")
                    return None, None
                except sr.UnknownValueError:
                    print("Could not understand audio")
                    return None, None
                except sr.RequestError as e:
                    print(f"Recognition error: {e}")
                    return None, None
        except Exception as e:
            print(f"Microphone access error: {e}")
            return None, None
    
    def continuous_listen(self):
        """Continuous listening loop (runs in separate thread)"""
        if self.microphone and self.recognizer:
            try:
                print("Adjusting for ambient noise...")
                with self.microphone as source:
                    self.recognizer.adjust_for_ambient_noise(source, duration=1)
                print("Ready for voice commands!")
            except Exception as e:
                print(f"Error adjusting for ambient noise: {e}")
                
        while self.is_listening:
            if self.tts_active:
                time.sleep(0.1)
                continue
            if time.time() - self.last_command_time < self.command_cooldown:
                time.sleep(0.1)
                continue
            command, raw_text = self.listen_for_command()
            if command and self.callback:
                self.last_command_time = time.time()
                self.callback(command, raw_text)
            time.sleep(0.3)  # small delay to avoid CPU overload
    
    def start_listening(self, callback):
        """Start voice command listener in background"""
        if self.is_listening:
            return
        self.callback = callback
        self.is_listening = True
        self.listener_thread = threading.Thread(target=self.continuous_listen, daemon=True)
        self.listener_thread.start()
        self.speak("Voice control activated. Listening.")
    
    def stop_listening(self):
        """Stop voice command listener"""
        self.is_listening = False
        if self.listener_thread:
            self.listener_thread.join(timeout=1)
        self.speak("Voice control deactivated.")
    
    def get_microphone_status(self):
        """Check if microphone is available"""
        if not self.microphone:
            return False
        try:
            with self.microphone as source:
                pass
            return True
        except:
            return False