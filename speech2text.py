#!/usr/bin/env python3
"""
Telegram Whisper Speech-to-Text Bot
A bot that transcribes voice messages and audio files using OpenAI's Whisper.
Uses FFmpeg from system PATH.
"""

import os
import sys
import tempfile
import logging
import subprocess
from pathlib import Path
from typing import Optional

import whisper
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes
)
from pydub import AudioSegment
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Configuration
WHISPER_MODEL = "base"  # Options: "tiny", "base", "small", "medium", "large"
TELEGRAM_BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')


def check_ffmpeg_installation():
    """Check if FFmpeg is installed and accessible in system PATH."""
    print("🔍 Checking FFmpeg installation...")

    try:
        # Try to run ffmpeg -version
        result = subprocess.run(
            ['ffmpeg', '-version'],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode == 0:
            # Extract version info
            version_line = result.stdout.split('\n')[0]
            version = version_line.split('version')[1].split()[0]
            print(f"✅ FFmpeg found in PATH: {version}")
            return True
        else:
            print(f"❌ FFmpeg returned error code: {result.returncode}")
            return False

    except FileNotFoundError:
        print("❌ FFmpeg not found in system PATH")
        print("\n💡 Please add FFmpeg to your system PATH:")
        print("1. Download FFmpeg from: https://ffmpeg.org/download.html")
        print("2. Extract to C:\\ffmpeg")
        print("3. Add C:\\ffmpeg\\bin to System Environment Variables")
        print("4. Restart your computer")
        return False

    except subprocess.TimeoutExpired:
        print("❌ FFmpeg check timed out")
        return False

    except Exception as e:
        print(f"❌ Error checking FFmpeg: {e}")
        return False


class WhisperBot:
    """Telegram bot that transcribes audio using Whisper."""

    def __init__(self):
        """Initialize the bot with Whisper model."""
        if not TELEGRAM_BOT_TOKEN:
            raise ValueError("❌ TELEGRAM_BOT_TOKEN not found in .env file!")

        # Check FFmpeg before loading model
        if not check_ffmpeg_installation():
            raise RuntimeError("FFmpeg is not available. Please install FFmpeg and add it to PATH.")

        logger.info(f"🚀 Initializing WhisperBot with model: {WHISPER_MODEL}")

        try:
            self.model = whisper.load_model(WHISPER_MODEL)
            logger.info("✅ Whisper model loaded successfully")
        except Exception as e:
            logger.error(f"❌ Failed to load Whisper model: {e}")
            raise

    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /start command."""
        user = update.effective_user

        welcome_message = (
            f"👋 Hello {user.first_name}!\n\n"
            f"Send me a voice message or audio file and I'll transcribe it for you!\n\n"
            f"Commands:\n"
            f"/help - How to use\n"
            f"/model - Show current model"
        )

        await update.message.reply_text(welcome_message)

    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /help command."""
        help_text = (
            "🤖 **How to use:**\n\n"
            "• Send a voice message\n"
            "• Or send an audio file (MP3, M4A, WAV, OGG)\n"
            "• I'll reply with the transcribed text\n\n"
            "📱 Works with voice notes up to 20MB"
        )

        await update.message.reply_text(help_text)

    async def model_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /model command."""
        model_info = f"Current model: `{WHISPER_MODEL}`"
        await update.message.reply_text(model_info)

    async def status_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /status command."""
        status_text = "✅ Bot is online and ready"
        await update.message.reply_text(status_text)

    def convert_audio_to_wav(self, input_path: str) -> str:
        """
        Convert any audio file to WAV format for Whisper using FFmpeg.
        """
        try:
            logger.info(f"Converting audio: {input_path}")

            # Create output path with .wav extension
            output_path = input_path.rsplit('.', 1)[0] + '.wav'

            # Use FFmpeg to convert to WAV format
            cmd = [
                'ffmpeg',
                '-i', input_path,  # Input file
                '-acodec', 'pcm_s16le',  # Audio codec (16-bit PCM)
                '-ar', '16000',  # Sample rate (16kHz - optimal for Whisper)
                '-ac', '1',  # Mono channel
                '-y',  # Overwrite output file if exists
                output_path  # Output file
            ]

            logger.info(f"Running FFmpeg command: {' '.join(cmd)}")

            # Execute FFmpeg command
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=30  # 30 second timeout
            )

            if result.returncode == 0:
                if os.path.exists(output_path):
                    file_size = os.path.getsize(output_path) / 1024  # Size in KB
                    logger.info(f"✅ Conversion successful: {output_path} ({file_size:.1f} KB)")
                    return output_path
                else:
                    logger.error("❌ Output file was not created")
                    return input_path
            else:
                logger.error(f"❌ FFmpeg command failed: {result.stderr}")
                # Try pydub as fallback
                return self._fallback_conversion(input_path, output_path)

        except subprocess.TimeoutExpired:
            logger.error("❌ FFmpeg conversion timed out after 30 seconds")
            return input_path
        except Exception as e:
            logger.error(f"❌ Audio conversion failed: {e}")
            return input_path

    def _fallback_conversion(self, input_path: str, output_path: str) -> str:
        """Fallback conversion using pydub if FFmpeg fails."""
        try:
            logger.info("🔄 Trying fallback conversion with pydub...")
            audio = AudioSegment.from_file(input_path)
            audio.export(output_path, format="wav")
            logger.info(f"✅ Fallback conversion successful: {output_path}")
            return output_path
        except Exception as e:
            logger.error(f"❌ Fallback conversion also failed: {e}")
            return input_path

    def transcribe_audio(self, audio_path: str) -> Optional[str]:
        """
        Transcribe audio file using Whisper.
        """
        try:
            logger.info(f"Transcribing audio: {audio_path}")

            # Check if file exists and has content
            if not os.path.exists(audio_path):
                logger.error(f"❌ Audio file not found: {audio_path}")
                return None

            file_size = os.path.getsize(audio_path)
            if file_size == 0:
                logger.error("❌ Audio file is empty")
                return "Audio file is empty. Please send a valid audio message."

            # Perform transcription
            result = self.model.transcribe(
                audio_path,
                fp16=False,  # Use FP32 for better compatibility
                language=None,  # Auto-detect language
                task="transcribe"
            )

            transcription = result.get("text", "").strip()

            if transcription:
                logger.info(f"✅ Transcription successful ({len(transcription)} characters)")
                return transcription
            else:
                logger.warning("⚠️ Transcription returned empty text")
                return None

        except Exception as e:
            logger.error(f"❌ Transcription failed: {e}")
            return None

    async def handle_audio_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """
        Handle incoming voice messages and audio files.
        """
        user = update.effective_user
        logger.info(f"📥 Received audio from user: {user.username or user.id}")

        # Send processing message
        processing_msg = await update.message.reply_text("🎤 Transcribing...")

        temp_files = []

        try:
            # Get the file from Telegram
            if update.message.voice:
                file = await update.message.voice.get_file()
                file_type = "voice message"
            elif update.message.audio:
                file = await update.message.audio.get_file()
                file_type = "audio file"
            else:
                await update.message.reply_text("❌ Please send a voice message or audio file.")
                return

            logger.info(f"📥 Downloading {file_type}...")

            # Create temporary file with appropriate extension
            file_extension = '.ogg' if update.message.voice else '.mp3'
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_extension) as tmp_file:
                temp_path = tmp_file.name
                temp_files.append(temp_path)

            # Download the file
            await file.download_to_drive(temp_path)
            file_size = os.path.getsize(temp_path) / 1024  # Size in KB
            logger.info(f"✅ Downloaded: {file_size:.1f} KB")

            # Convert to WAV if needed
            if not temp_path.endswith('.wav'):
                logger.info("🔄 Converting to WAV format...")
                wav_path = self.convert_audio_to_wav(temp_path)
                if wav_path != temp_path and os.path.exists(wav_path):
                    temp_files.append(wav_path)
                    audio_path = wav_path
                    logger.info("✅ Conversion complete")
                else:
                    logger.error("❌ Conversion failed, using original file")
                    audio_path = temp_path
            else:
                audio_path = temp_path

            logger.info("🎤 Transcribing with Whisper...")

            # Transcribe the audio
            transcription = self.transcribe_audio(audio_path)

            if transcription:
                # Send JUST the transcription text
                await update.message.reply_text(transcription)
                logger.info("✅ Transcription sent to user")
            else:
                await update.message.reply_text(
                    "❌ Could not transcribe the audio. Please try again."
                )

        except Exception as e:
            logger.error(f"❌ Error in audio processing: {e}")
            await update.message.reply_text(
                "❌ Error processing audio. Please try again."
            )

        finally:
            # Clean up temporary files
            for file_path in temp_files:
                try:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                        logger.debug(f"🧹 Cleaned up: {file_path}")
                except Exception as e:
                    logger.warning(f"Could not delete temp file {file_path}: {e}")

            # Delete processing message
            try:
                await processing_msg.delete()
            except:
                pass

    async def error_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle errors in the bot."""
        logger.error(f"Update {update} caused error: {context.error}")

        # Try to send error to user
        try:
            if update and update.effective_message:
                await update.effective_message.reply_text(
                    "❌ Sorry, an error occurred. Please try again."
                )
        except:
            pass

    def setup_handlers(self, application: Application):
        """Set up all command and message handlers."""
        # Command handlers
        application.add_handler(CommandHandler("start", self.start_command))
        application.add_handler(CommandHandler("help", self.help_command))
        application.add_handler(CommandHandler("model", self.model_command))
        application.add_handler(CommandHandler("status", self.status_command))

        # Message handlers
        application.add_handler(MessageHandler(
            filters.VOICE | filters.AUDIO,
            self.handle_audio_message
        ))

        # Error handler
        application.add_error_handler(self.error_handler)

        logger.info("✅ Handlers setup complete")

    def run(self):
        """Start the bot."""
        try:
            # Create application
            application = Application.builder().token(TELEGRAM_BOT_TOKEN).build()

            # Setup handlers
            self.setup_handlers(application)

            # Print startup info
            print("\n" + "=" * 50)
            print("🤖 TELEGRAM WHISPER BOT")
            print("=" * 50)
            print(f"Model: {WHISPER_MODEL}")
            print(f"FFmpeg: ✅ System PATH")
            print(f"Token: {TELEGRAM_BOT_TOKEN[:10]}...")
            print("Status: ✅ READY")
            print("\n📡 Bot is running...")
            print("🛑 Press Ctrl+C to stop")
            print("=" * 50 + "\n")

            # Start polling
            application.run_polling(
                drop_pending_updates=True,
                allowed_updates=Update.ALL_TYPES
            )

        except KeyboardInterrupt:
            print("\n\n👋 Bot stopped by user")
            sys.exit(0)
        except Exception as e:
            logger.error(f"❌ Bot failed to start: {e}")
            print(f"\n❌ ERROR: {e}")
            sys.exit(1)


def check_dependencies():
    """Check if all required dependencies are installed."""
    required_packages = [
        ("python-telegram-bot", "telegram"),
        ("openai-whisper", "whisper"),
        ("pydub", "pydub"),
        ("python-dotenv", "dotenv")
    ]

    print("🔍 Checking Python dependencies...")

    missing_packages = []

    for package, import_name in required_packages:
        try:
            __import__(import_name)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package}")
            missing_packages.append(package)

    if missing_packages:
        print(f"\n📦 Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install " + " ".join(missing_packages))
        return False

    return True


def main():
    """Main entry point."""
    print("\n" + "=" * 50)
    print("🚀 Telegram Whisper Bot")
    print("=" * 50)

    # Check dependencies
    if not check_dependencies():
        print("\n❌ Missing Python dependencies. Please install them first.")
        sys.exit(1)

    # Check for token
    if not TELEGRAM_BOT_TOKEN:
        print("\n❌ ERROR: TELEGRAM_BOT_TOKEN not found!")
        print("\n📝 Create a .env file with:")
        print("TELEGRAM_BOT_TOKEN=your_bot_token_here")
        print("\n🔗 Get token from @BotFather on Telegram")
        sys.exit(1)

    try:
        bot = WhisperBot()
        bot.run()
    except RuntimeError as e:
        print(f"\n❌ {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Failed to start bot: {e}")
        print("\n💡 Troubleshooting tips:")
        print("1. Make sure FFmpeg is in PATH (restart computer after adding)")
        print("2. Check your .env file has the correct token")
        print("3. Test FFmpeg manually: open CMD and type 'ffmpeg -version'")
        print("4. Try a smaller model: set WHISPER_MODEL = 'tiny'")
        sys.exit(1)


if __name__ == '__main__':
    main()