# Lead Conversion Feature Engineering Pipeline

## Overview
Production-ready feature engineering pipeline for CRM lead conversion prediction with proper temporal split and leakage prevention.

## Features
✅ **Data Loading**: Reads leads.csv, activities.csv, pipeline_stages.csv, targets.csv
✅ **Feature Engineering**: 40+ features including rolling windows (7d, 14d, 30d)
✅ **Leakage Prevention**: Temporal split, K-Fold target encoding, activity filtering
✅ **Stage Durations**: qualification_duration, demo_duration, proposal_duration
✅ **Complete Metadata**: feature_metadata.json with all parameters

## Project Structure