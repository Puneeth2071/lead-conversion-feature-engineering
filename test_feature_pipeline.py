# test_feature_pipeline.py - Comprehensive Tests for Feature Pipeline

import unittest
import pandas as pd
import numpy as np
import json
import os
import sys
from datetime import datetime, timedelta

class TestFeaturePipeline(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        """Set up test data in data/ directory"""
        np.random.seed(42)
        n = 1000
        
        os.makedirs('data', exist_ok=True)
        os.makedirs('output', exist_ok=True)
        
        # Create test leads.csv
        leads = pd.DataFrame({
            'lead_id': range(1, n+1),
            'age': np.random.randint(22, 65, n),
            'job_title': np.random.choice(['Manager', 'Executive', 'Analyst'], n),
            'industry': np.random.choice(['Technology', 'Finance', 'Healthcare'], n),
            'company_revenue_bracket': np.random.choice(['<1M', '1M-10M', '10M-50M', '>50M'], n),
            'lead_source': np.random.choice(['Website', 'LinkedIn', 'Email'], n),
            'created_at': pd.date_range(start='2024-01-01', periods=n, freq='D')[:n]
        })
        leads.to_csv('data/leads.csv', index=False)
        
        # Create test activities.csv
        activity_types = ['email_sent', 'email_opened', 'call_made', 'demo_scheduled', 'proposal_sent', 'meeting_held']
        activities = pd.DataFrame({
            'lead_id': np.random.choice(range(1, n+1), n*2),
            'activity_type': np.random.choice(activity_types, n*2),
            'activity_timestamp': pd.date_range(start='2024-01-15', periods=n*2, freq='H')[:n*2],
            'duration_minutes': np.random.uniform(1, 60, n*2)
        })
        activities.to_csv('data/activities.csv', index=False)
        
        # Create test pipeline_stages.csv
        stages = pd.DataFrame({
            'lead_id': range(1, n+1),
            'stage': np.random.choice(['prospecting', 'qualification', 'demo', 'proposal', 'closed_won'], n),
            'stage_enter_timestamp': pd.date_range(start='2024-01-10', periods=n, freq='D')[:n],
            'stage_exit_timestamp': pd.date_range(start='2024-01-20', periods=n, freq='D')[:n]
        })
        stages.to_csv('data/pipeline_stages.csv', index=False)
        
        # Create test targets.csv
        targets = pd.DataFrame({
            'lead_id': range(1, n+1),
            'converted_30d': np.random.choice([0, 1], n, p=[0.6, 0.4])
        })
        targets.to_csv('data/targets.csv', index=False)
    
    def test_01_output_files_exist(self):
        """Test that output files are created"""
        import feature_pipeline
        # Pipeline will create outputs
        self.assertTrue(os.path.exists('output/X_train_features.csv'))
        self.assertTrue(os.path.exists('output/X_test_features.csv'))
        self.assertTrue(os.path.exists('output/feature_metadata.json'))
    
    def test_02_train_features_valid(self):
        """Test train features have correct format"""
        df = pd.read_csv('output/X_train_features.csv')
        self.assertGreater(len(df), 0)
        self.assertGreater(df.shape[1], 10)
        self.assertFalse(df.isnull().any().any())
    
    def test_03_test_features_valid(self):
        """Test test features have correct format"""
        df = pd.read_csv('output/X_test_features.csv')
        self.assertGreater(len(df), 0)
        self.assertGreater(df.shape[1], 10)
        self.assertFalse(df.isnull().any().any())
    
    def test_04_feature_consistency(self):
        """Test train and test have same features"""
        train = pd.read_csv('output/X_train_features.csv')
        test = pd.read_csv('output/X_test_features.csv')
        self.assertEqual(train.shape[1], test.shape[1])
    
    def test_05_metadata_valid(self):
        """Test metadata is valid JSON with required fields"""
        with open('output/feature_metadata.json') as f:
            metadata = json.load(f)
        
        required_fields = [
            'pipeline_version', 'random_seed', 'cutoff_days', 
            'split_method', 'target_column', 'num_features',
            'feature_names', 'train_shape', 'test_shape',
            'activity_types', 'rolling_windows', 'stage_features'
        ]
        for field in required_fields:
            self.assertIn(field, metadata)
        
        self.assertEqual(metadata['target_column'], 'converted_30d')
        self.assertEqual(metadata['split_method'], 'temporal')
    
    def test_06_no_target_leakage(self):
        """Test target column not in features"""
        train = pd.read_csv('output/X_train_features.csv')
        test = pd.read_csv('output/X_test_features.csv')
        self.assertNotIn('converted_30d', train.columns)
        self.assertNotIn('converted_30d', test.columns)
    
    def test_07_no_lead_id_leakage(self):
        """Test lead_id not in features"""
        train = pd.read_csv('output/X_train_features.csv')
        test = pd.read_csv('output/X_test_features.csv')
        self.assertNotIn('lead_id', train.columns)
        self.assertNotIn('lead_id', test.columns)
    
    def test_08_rolling_features_exist(self):
        """Test rolling window features exist"""
        train = pd.read_csv('output/X_train_features.csv')
        rolling_cols = ['email_sent_7d', 'email_opened_14d', 'meeting_held_30d']
        for col in rolling_cols:
            self.assertIn(col, train.columns)
    
    def test_09_stage_features_exist(self):
        """Test stage duration features exist"""
        train = pd.read_csv('output/X_train_features.csv')
        stage_cols = ['qualification_duration', 'demo_duration', 'proposal_duration']
        for col in stage_cols:
            self.assertIn(col, train.columns)
    
    def test_10_revenue_mapping(self):
        """Test revenue brackets are correctly mapped"""
        train = pd.read_csv('output/X_train_features.csv')
        if 'company_revenue_score' in train.columns:
            valid_scores = [0, 1, 2, 3, 4]
            self.assertTrue(train['company_revenue_score'].isin(valid_scores).all())
    
    def test_11_temporal_split(self):
        """Test temporal split prevents data leakage"""
        with open('output/feature_metadata.json') as f:
            metadata = json.load(f)
        
        train_end = pd.to_datetime(metadata['train_date_range']['end'])
        test_start = pd.to_datetime(metadata['test_date_range']['start'])
        self.assertLess(train_end, test_start)
    
    def test_12_scaling(self):
        """Test features are scaled (mean ≈ 0)"""
        train = pd.read_csv('output/X_train_features.csv')
        numeric_cols = train.select_dtypes(include=[np.number]).columns
        numeric_means = train[numeric_cols].mean().abs()
        numeric_means = numeric_means[numeric_means < 100]
        self.assertLess(numeric_means.mean(), 0.1)
    
    def test_13_no_null_values(self):
        """Test no null values in features"""
        train = pd.read_csv('output/X_train_features.csv')
        test = pd.read_csv('output/X_test_features.csv')
        self.assertFalse(train.isnull().any().any())
        self.assertFalse(test.isnull().any().any())
    
    def test_14_correct_activity_types(self):
        """Test only task activity types are used"""
        with open('output/feature_metadata.json') as f:
            metadata = json.load(f)
        
        expected_activities = [
            'email_sent', 'email_opened', 'call_made',
            'demo_scheduled', 'proposal_sent', 'meeting_held'
        ]
        self.assertEqual(set(metadata['activity_types']), set(expected_activities))
    
    def test_15_engagement_scores(self):
        """Test engagement scores exist and are non-negative"""
        train = pd.read_csv('output/X_train_features.csv')
        score_cols = ['engagement_score_7d', 'engagement_score_14d', 'engagement_score_30d']
        for col in score_cols:
            self.assertIn(col, train.columns)
            self.assertTrue((train[col] >= 0).all())
    
    def test_16_pipeline_velocity(self):
        """Test pipeline velocity is calculated correctly"""
        train = pd.read_csv('output/X_train_features.csv')
        self.assertIn('pipeline_velocity', train.columns)
        self.assertTrue((train['pipeline_velocity'] >= 0).all())
    
    @classmethod
    def tearDownClass(cls):
        """Clean up test files"""
        import shutil
        # Keep output for verification
        if os.path.exists('data'):
            shutil.rmtree('data')

if __name__ == '__main__':
    # Run pipeline first
    import feature_pipeline
    unittest.main()