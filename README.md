# 🤖 Telegram Whisper Bot

A Telegram bot that transcribes voice messages and audio files to text using OpenAI's Whisper speech recognition model. Send voice messages or audio files, and get instant text transcriptions.

## ✨ Features

- 🎤 **Voice Message Transcription**: Automatically transcribe Telegram voice messages
- 🎵 **Audio File Support**: Works with MP3, M4A, WAV, OGG files
- 🌍 **Multi-language**: Supports 99+ languages with automatic detection
- ⚡ **Fast Processing**: Uses efficient Whisper models for quick transcription
- 🔄 **FFmpeg Integration**: Automatically converts audio to optimal format
- 🧹 **Automatic Cleanup**: Removes temporary files after processing
- 📱 **User-friendly**: Simple commands and clear feedback
- 🔧 **Configurable**: Choose from different Whisper model sizes

## 📋 Prerequisites

### System Requirements
- **FFmpeg** installed and added to system PATH
- **Python 3.8+**
- At least **1GB RAM** (more for larger models)
- **Telegram account** and bot token from @BotFather

## 🚀 Quick Installation

### 1. Get Your Telegram Bot Token
1. Open Telegram and search for **@BotFather**
2. Send `/newbot` and follow the instructions
3. Copy your bot token (looks like: `1234567890:ABCdefGHIjklMNOpqrsTUVwxyz`)

### 2. Install FFmpeg

#### **Windows:**
1. Download FFmpeg from [ffmpeg.org](https://ffmpeg.org/download.html)
2. Extract to `C:\ffmpeg`
3. Add `C:\ffmpeg\bin` to System Environment Variables
4. Restart your computer
5. Verify installation: `ffmpeg -version`

  
pip install -r requirements.txt

