#!/bin/bash

# This script will exit immediately if any command fails

if [ $? -ne 0 ]; then
    echo "ERROR: Could not find the virtual environment."
    echo "Make sure your venv is named 'venv' and is in the project directory."
    exit 1
fi

echo "=================================================="
echo "Starting Data Preparation..."
echo "=================================================="
python3 data_preprocessing.py
# 1. Run the data preparation script
python3 prepare_data.py

if [ $? -ne 0 ]; then
    echo "ERROR: Data preparation failed."
    exit 1
fi

echo "=================================================="
echo "Starting Model Training..."
echo "=================================================="

# 2. Run the main training script
python3 main.py

if [ $? -ne 0 ]; then
    echo "ERROR: Model training failed."
    exit 1
fi

echo "=================================================="
echo "All processes completed successfully."
echo "You can now run 'python3 app.py' to start the web app."
echo "=================================================="