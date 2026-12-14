#!/bin/bash
# Verifier entry point: grade /app/answer.json against /tests/gold.json and write /logs/verifier/reward.json.
python3 /tests/grade.py /app/answer.json /tests/gold.json /logs/verifier
