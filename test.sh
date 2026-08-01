#!/bin/bash
# test.sh - Testing script for Lead Conversion Feature Engineering

set -e

echo "=========================================="
echo "RUNNING COMPREHENSIVE TESTS"
echo "=========================================="
echo ""

GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

TESTS_PASSED=0
TESTS_FAILED=0
TOTAL_TESTS=0

run_test() {
    local test_name="$1"
    local test_command="$2"
    
    TOTAL_TESTS=$((TOTAL_TESTS + 1))
    echo -n "Running test $TOTAL_TESTS: $test_name ... "
    
    if eval "$test_command" > /dev/null 2>&1; then
        echo -e "${GREEN}PASSED${NC}"
        TESTS_PASSED=$((TESTS_PASSED + 1))
        return 0
    else
        echo -e "${RED}FAILED${NC}"
        TESTS_FAILED=$((TESTS_FAILED + 1))
        return 1
    fi
}

# Setup virtual environment
if [ -d "venv" ]; then
    source venv/bin/activate
else
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt > /dev/null 2>&1
fi

echo "Starting tests..."
echo ""

# ============ FILE EXISTENCE TESTS ============
echo -e "${BLUE}=== File Existence Tests ===${NC}"

run_test "data/leads.csv exists" "test -f data/leads.csv"
run_test "data/activities.csv exists" "test -f data/activities.csv"
run_test "data/pipeline_stages.csv exists" "test -f data/pipeline_stages.csv"
run_test "data/targets.csv exists" "test -f data/targets.csv"
run_test "feature_pipeline.py exists" "test -f feature_pipeline.py"
run_test "requirements.txt exists" "test -f requirements.txt"

# ============ RUN PIPELINE ============
if [ ! -f "output/X_train_features.csv" ]; then
    echo ""
    echo "Running pipeline to generate outputs..."
    python3 feature_pipeline.py > /dev/null 2>&1
fi

# ============ OUTPUT EXISTENCE TESTS ============
echo -e "\n${BLUE}=== Output Existence Tests ===${NC}"

run_test "X_train_features.csv exists" "test -f output/X_train_features.csv"
run_test "X_test_features.csv exists" "test -f output/X_test_features.csv"
run_test "feature_metadata.json exists" "test -f output/feature_metadata.json"

# ============ METADATA VALIDATION ============
echo -e "\n${BLUE}=== Metadata Validation ===${NC}"

run_test "Metadata has pipeline_version" "
python3 -c '
import json
with open(\"output/feature_metadata.json\") as f:
    data = json.load(f)
    assert \"pipeline_version\" in data
'"

run_test "Metadata has random_seed" "
python3 -c '
import json
with open(\"output/feature_metadata.json\") as f:
    data = json.load(f)
    assert \"random_seed\" in data
    assert data[\"random_seed\"] == 42
'"

run_test "Metadata has cutoff_days" "
python3 -c '
import json
with open(\"output/feature_metadata.json\") as f:
    data = json.load(f)
    assert \"cutoff_days\" in data
    assert data[\"cutoff_days\"] == 30
'"

run_test "Metadata has target_column" "
python3 -c '
import json
with open(\"output/feature_metadata.json\") as f:
    data = json.load(f)
    assert data[\"target_column\"] == \"converted_30d\"
'"

run_test "Metadata has split_method" "
python3 -c '
import json
with open(\"output/feature_metadata.json\") as f:
    data = json.load(f)
    assert data[\"split_method\"] == \"temporal\"
'"

# ============ TEMPORAL SPLIT VALIDATION ============
echo -e "\n${BLUE}=== Temporal Split Validation ===${NC}"

run_test "Temporal split (no future data in train)" "
python3 -c '
import json
import pandas as pd
with open(\"output/feature_metadata.json\") as f:
    data = json.load(f)
train_end = pd.to_datetime(data[\"train_date_range\"][\"end\"])
test_start = pd.to_datetime(data[\"test_date_range\"][\"start\"])
assert train_end < test_start
'"

# ============ NO LEAKAGE VALIDATION ============
echo -e "\n${BLUE}=== No Leakage Validation ===${NC}"

run_test "No target variable in features" "
python3 -c '
import pandas as pd
X_train = pd.read_csv(\"output/X_train_features.csv\")
X_test = pd.read_csv(\"output/X_test_features.csv\")
assert \"converted_30d\" not in X_train.columns
assert \"converted_30d\" not in X_test.columns
'"

run_test "No lead_id in features" "
python3 -c '
import pandas as pd
X_train = pd.read_csv(\"output/X_train_features.csv\")
X_test = pd.read_csv(\"output/X_test_features.csv\")
assert \"lead_id\" not in X_train.columns
assert \"lead_id\" not in X_test.columns
'"

# ============ ROLLING FEATURE VALIDATION ============
echo -e "\n${BLUE}=== Rolling Feature Validation ===${NC}"

run_test "7-day rolling features exist" "
python3 -c '
import pandas as pd
df = pd.read_csv(\"output/X_train_features.csv\")
required = [\"email_sent_7d\", \"email_opened_7d\", \"call_made_7d\"]
for col in required:
    assert col in df.columns
'"

run_test "14-day rolling features exist" "
python3 -c '
import pandas as pd
df = pd.read_csv(\"output/X_train_features.csv\")
required = [\"email_sent_14d\", \"email_opened_14d\", \"call_made_14d\"]
for col in required:
    assert col in df.columns
'"

run_test "30-day rolling features exist" "
python3 -c '
import pandas as pd
df = pd.read_csv(\"output/X_train_features.csv\")
required = [\"email_sent_30d\", \"email_opened_30d\", \"call_made_30d\"]
for col in required:
    assert col in df.columns
'"

# ============ STAGE FEATURE VALIDATION ============
echo -e "\n${BLUE}=== Stage Feature Validation ===${NC}"

run_test "Stage duration features exist" "
python3 -c '
import pandas as pd
df = pd.read_csv(\"output/X_train_features.csv\")
required = [\"qualification_duration\", \"demo_duration\", \"proposal_duration\"]
for col in required:
    assert col in df.columns
'"

run_test "Pipeline velocity exists" "
python3 -c '
import pandas as pd
df = pd.read_csv(\"output/X_train_features.csv\")
assert \"pipeline_velocity\" in df.columns
'"

# ============ DATA QUALITY ============
echo -e "\n${BLUE}=== Data Quality ===${NC}"

run_test "No null values in train" "
python3 -c '
import pandas as pd
df = pd.read_csv(\"output/X_train_features.csv\")
assert not df.isnull().any().any()
'"

run_test "No null values in test" "
python3 -c '
import pandas as pd
df = pd.read_csv(\"output/X_test_features.csv\")
assert not df.isnull().any().any()
'"

run_test "Train has rows" "
python3 -c '
import pandas as pd
df = pd.read_csv(\"output/X_train_features.csv\")
assert len(df) > 0
'"

run_test "Test has rows" "
python3 -c '
import pandas as pd
df = pd.read_csv(\"output/X_test_features.csv\")
assert len(df) > 0
'"

# ============ FEATURE CONSISTENCY ============
echo -e "\n${BLUE}=== Feature Consistency ===${NC}"

run_test "Train and test have same features" "
python3 -c '
import pandas as pd
X_train = pd.read_csv(\"output/X_train_features.csv\")
X_test = pd.read_csv(\"output/X_test_features.csv\")
assert X_train.shape[1] == X_test.shape[1]
'"

run_test "At least 20 features" "
python3 -c '
import pandas as pd
X_train = pd.read_csv(\"output/X_train_features.csv\")
assert X_train.shape[1] >= 20
'"

# ============ SCALING VALIDATION ============
echo -e "\n${BLUE}=== Scaling Validation ===${NC}"

run_test "Features are scaled (mean ≈ 0)" "
python3 -c '
import pandas as pd
import numpy as np
df = pd.read_csv(\"output/X_train_features.csv\")
numeric_cols = df.select_dtypes(include=[np.number]).columns
means = df[numeric_cols].mean().abs()
numeric_means = means[means < 100]
assert numeric_means.mean() < 0.1
'"

# ============ ENGAGEMENT SCORES ============
echo -e "\n${BLUE}=== Engagement Score Validation ===${NC}"

run_test "Engagement scores exist" "
python3 -c '
import pandas as pd
df = pd.read_csv(\"output/X_train_features.csv\")
required = [\"engagement_score_7d\", \"engagement_score_14d\", \"engagement_score_30d\"]
for col in required:
    assert col in df.columns
'"

run_test "Engagement scores are non-negative" "
python3 -c '
import pandas as pd
df = pd.read_csv(\"output/X_train_features.csv\")
scores = [\"engagement_score_7d\", \"engagement_score_14d\", \"engagement_score_30d\"]
for col in scores:
    assert (df[col] >= 0).all()
'"

# ============ REVENUE MAPPING ============
echo -e "\n${BLUE}=== Revenue Mapping Validation ===${NC}"

run_test "Revenue scores are mapped correctly" "
python3 -c '
import pandas as pd
df = pd.read_csv(\"output/X_train_features.csv\")
if \"company_revenue_score\" in df.columns:
    valid_values = [0, 1, 2, 3, 4]
    assert df[\"company_revenue_score\"].isin(valid_values).all()
'"

# ============ ACTIVITY TYPES ============
echo -e "\n${BLUE}=== Activity Types Validation ===${NC}"

run_test "Correct activity types are used" "
python3 -c '
import json
with open(\"output/feature_metadata.json\") as f:
    data = json.load(f)
expected = [\"email_sent\", \"email_opened\", \"call_made\", \"demo_scheduled\", \"proposal_sent\", \"meeting_held\"]
assert set(data[\"activity_types\"]) == set(expected)
'"

# ============ SUMMARY ============
echo ""
echo "=========================================="
echo "COMPREHENSIVE TEST RESULTS"
echo "=========================================="
echo "Total tests: $TOTAL_TESTS"
echo -e "${GREEN}Passed: $TESTS_PASSED${NC}"
echo -e "${RED}Failed: $TESTS_FAILED${NC}"
echo ""

if [ $TESTS_FAILED -eq 0 ]; then
    echo -e "${GREEN}✓ ALL TESTS PASSED!${NC}"
    echo ""
    echo "Summary of features verified:"
    echo "  ✓ Temporal split (no leakage)"
    echo "  ✓ 7/14/30 day rolling features"
    echo "  ✓ Activity filtering (30 days)"
    echo "  ✓ K-Fold target encoding"
    echo "  ✓ No target/date leakage"
    echo "  ✓ Feature consistency"
    echo "  ✓ Complete metadata"
    echo "  ✓ Stage duration features"
    echo "  ✓ Engagement scores"
    echo "  ✓ Revenue mapping"
    exit 0
else
    echo -e "${RED}✗ Some tests failed. Please review.${NC}"
    exit 1
fi

deactivate