@ECHO OFF
TITLE Skin Cancer Project Runner

ECHO ==================================================
ECHO Activating virtual environment...
ECHO ==================================================
CALL venv\Scripts\activate.bat

IF %ERRORLEVEL% NEQ 0 (
    ECHO ERROR: Could not find the virtual environment.
    ECHO Make sure your venv is named 'venv' and is in the project directory.
    PAUSE
    GOTO :EOF
)

ECHO ==================================================
ECHO Starting Data Preparation...
ECHO (This will automatically start training after)
ECHO ==================================================
python data_preprocessing.py
python prepare_data.py
python main.py


IF %ERRORLEVEL% NEQ 0 (
    ECHO ERROR: The script failed during preparation or training.
    PAUSE
    GOTO :EOF
)



PAUSE