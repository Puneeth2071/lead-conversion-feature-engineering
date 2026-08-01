#!/bin/bash
# solve.sh - Main execution script for Lead Conversion Feature Engineering

set -e

echo "=========================================="
echo "LEAD CONVERSION FEATURE ENGINEERING"
echo "=========================================="
echo ""

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_status() { echo -e "${GREEN}[✓]${NC} $1"; }
print_error() { echo -e "${RED}[✗]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[!]${NC} $1"; }
print_info() { echo -e "${BLUE}[i]${NC} $1"; }

# Check Python
if ! command -v python3 &> /dev/null; then
    print_error "Python3 is not installed"
    exit 1
fi

PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
print_status "Python version: $PYTHON_VERSION"

# Create virtual environment
if [ ! -d "venv" ]; then
    print_status "Creating virtual environment..."
    python3 -m venv venv
else
    print_status "Virtual environment already exists"
fi

# Activate and install
source venv/bin/activate
print_status "Installing dependencies..."
pip install --upgrade pip > /dev/null 2>&1
pip install -r requirements.txt > /dev/null 2>&1

# Create directories
mkdir -p data output logs

# Check input files
print_info "Checking input files..."
required_files=("data/leads.csv" "data/activities.csv" "data/pipeline_stages.csv" "data/targets.csv")
missing_files=()
for file in "${required_files[@]}"; do
    if [ ! -f "$file" ]; then
        missing_files+=("$file")
    fi
done

if [ ${#missing_files[@]} -gt 0 ]; then
    print_warning "Missing input files: ${missing_files[*]}"
    print_info "Creating sample data files..."
    python3 -c "
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)
n = 1000

# leads.csv
leads = pd.DataFrame({
    'lead_id': range(1, n+1),
    'age': np.random.randint(22, 65, n),
    'job_title': np.random.choice(['Manager', 'Executive', 'Analyst', 'Consultant', 'Director'], n),
    'industry': np.random.choice(['Technology', 'Finance', 'Healthcare', 'Retail', 'Manufacturing'], n),
    'company_revenue_bracket': np.random.choice(['<1M', '1M-10M', '10M-50M', '>50M'], n),
    'lead_source': np.random.choice(['Website', 'LinkedIn', 'Email', 'Referral', 'Conference'], n),
    'created_at': pd.date_range(start='2024-01-01', periods=n, freq='D')
})
leads.to_csv('data/leads.csv', index=False)

# activities.csv
activity_types = ['email_sent', 'email_opened', 'call_made', 'demo_scheduled', 'proposal_sent', 'meeting_held']
activities = pd.DataFrame({
    'lead_id': np.random.choice(range(1, n+1), n*3),
    'activity_type': np.random.choice(activity_types, n*3),
    'activity_timestamp': pd.date_range(start='2024-01-01', periods=n*3, freq='H'),
    'duration_minutes': np.random.uniform(1, 60, n*3)
})
activities.to_csv('data/activities.csv', index=False)

# pipeline_stages.csv
stages = ['prospecting', 'qualification', 'demo', 'proposal', 'closed_won', 'closed_lost']
pipeline = pd.DataFrame({
    'lead_id': range(1, n+1),
    'stage': np.random.choice(stages, n),
    'stage_enter_timestamp': pd.date_range(start='2024-01-10', periods=n, freq='D'),
    'stage_exit_timestamp': pd.date_range(start='2024-01-20', periods=n, freq='D')
})
pipeline.to_csv('data/pipeline_stages.csv', index=False)

# targets.csv
targets = pd.DataFrame({
    'lead_id': range(1, n+1),
    'converted_30d': np.random.choice([0, 1], n, p=[0.6, 0.4])
})
targets.to_csv('data/targets.csv', index=False)

print('✓ Sample data created successfully')
"
    print_status "Sample data created"
fi

# Run pipeline
print_status "Running feature pipeline..."
echo ""

START_TIME=$(date +%s)

python3 feature_pipeline.py 2>&1 | tee logs/run_$(date +%Y%m%d_%H%M%S).log

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo ""
print_status "Execution completed in ${ELAPSED} seconds"

# Verify outputs
echo ""
echo "=========================================="
echo "VERIFYING OUTPUTS"
echo "=========================================="

if [ -f "output/X_train_features.csv" ]; then
    print_status "X_train_features.csv created"
    LINES=$(wc -l < output/X_train_features.csv)
    print_info "  Lines: $LINES"
else
    print_warning "X_train_features.csv not found"
fi

if [ -f "output/X_test_features.csv" ]; then
    print_status "X_test_features.csv created"
    LINES=$(wc -l < output/X_test_features.csv)
    print_info "  Lines: $LINES"
else
    print_warning "X_test_features.csv not found"
fi

if [ -f "output/feature_metadata.json" ]; then
    print_status "feature_metadata.json created"
    SIZE=$(du -h output/feature_metadata.json | cut -f1)
    print_info "  Size: $SIZE"
else
    print_warning "feature_metadata.json not found"
fi

deactivate
print_status "Done!"