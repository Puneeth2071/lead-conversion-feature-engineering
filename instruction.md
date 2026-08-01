# Lead Conversion Feature Engineering Pipeline

## Task Description
Implement a feature engineering pipeline for CRM lead conversion prediction with proper temporal split and leakage prevention.

## Input Data Schema

### leads.csv
| Column | Type | Description |
|--------|------|-------------|
| lead_id | int | Unique lead identifier |
| age | int | Lead's age |
| job_title | string | Professional role |
| industry | string | Industry sector |
| company_revenue_bracket | string | Revenue bracket: <1M, 1M-10M, 10M-50M, >50M |
| lead_source | string | Acquisition channel |
| created_at | datetime | Lead creation timestamp |

### activities.csv
| Column | Type | Description |
|--------|------|-------------|
| lead_id | int | Lead identifier |
| activity_type | string | email_sent, email_opened, call_made, demo_scheduled, proposal_sent, meeting_held |
| activity_timestamp | datetime | Activity timestamp |
| duration_minutes | int | Activity duration in minutes |

### pipeline_stages.csv
| Column | Type | Description |
|--------|------|-------------|
| lead_id | int | Lead identifier |
| stage | string | prospecting, qualification, demo, proposal, closed_won, closed_lost |
| stage_enter_timestamp | datetime | Stage entry timestamp |
| stage_exit_timestamp | datetime | Stage exit timestamp |

### targets.csv
| Column | Type | Description |
|--------|------|-------------|
| lead_id | int | Lead identifier |
| converted_30d | int | 1 if converted within 30 days, else 0 |

## Output Requirements

### Features (X_train_features.csv, X_test_features.csv)
1. **Rolling Window Features** (7d, 14d, 30d):
   - Counts for: email_sent, email_opened, call_made, demo_scheduled, proposal_sent, meeting_held
   - Total activity count per window
   - Activity frequency and growth rate
   - Days since last activity

2. **Stage Duration Features**:
   - qualification_duration
   - demo_duration
   - proposal_duration
   - stage_transitions
   - total_days_in_pipeline
   - pipeline_velocity

3. **Engagement Features**:
   - engagement_score_7d, 14d, 30d
   - meeting_to_email_ratio
   - demo_to_meeting_ratio

4. **Company Features**:
   - company_revenue_score (mapped from brackets)
   - industry_encoded
   - company_revenue_bracket_encoded

5. **Demographic Features**:
   - age_group
   - seniority_score
   - job_title_encoded

### Metadata (feature_metadata.json)
- pipeline_version
- random_seed
- cutoff_days
- split_method (temporal)
- train_date_range, test_date_range
- num_features, feature_names
- feature_types
- encoding_maps
- global_mean
- scaling_params
- rolling_windows definition
- stage_features list
- revenue_bracket_mapping
- activity_types list

## Implementation Requirements

### 1. Data Loading
- Read all CSV files from `data/` directory
- Handle missing files with error
- Rename columns to match schema

### 2. Leakage Prevention
- **Activity Filtering**: Only activities within 30 days of lead creation
- **Temporal Split**: Split by created_at (80% train, 20% test)
- **Target Encoding**: K-Fold cross-validation (5 folds)
- **Scaling**: Fit on train only, transform test

### 3. Feature Engineering
- **Rolling Windows**: 7, 14, 30 days
- **Stage Durations**: Calculate from timestamps
- **Categorical Encoding**: OrdinalEncoder for categoricals
- **Revenue Mapping**: '<1M'→1, '1M-10M'→2, '10M-50M'→3, '>50M'→4

### 4. Output Files
- X_train_features.csv
- X_test_features.csv
- feature_metadata.json

## Execution

```bash
# Run pipeline
./solve.sh

# Run tests
./test.sh

# Or run directly
python feature_pipeline.py