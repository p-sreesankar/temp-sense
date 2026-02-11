import sys
import os

current_directory = os.path.dirname(os.path.abspath(__file__))

project_root = os.path.dirname(current_directory)

if project_root not in sys.path:
    sys.path.append(project_root)

from src.components.ingestion import load_data
from src.components.processing import split_data

print(load_data())
print(split_data())