from flask import Flask, request, jsonify
import joblib
import numpy as np
from datetime import datetime
import requests
import time
import os
from statistics import mean, median
import json
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import gc
import pandas as pd
import traceback
from sklearn.preprocessing import StandardScaler

# Import the AdvancedFeatureEngineering class directly from train_model
from train_model import AdvancedFeatureEngineering

app = Flask(__name__)

ETHERSCAN_API_KEY = "Y7XWRKE2HMS8IBMAC9GEXGDD8HT43VC5JS" 
ETHERSCAN_BASE_URL = "https://api.etherscan.io/api"
RATE_LIMIT_DELAY = 0.2 

class InferenceFeatureEngineering:
    """Special version of feature engineering for inference with a single sample"""
    
    def __init__(self, original_feature_engineer=None):
        self.original_feature_engineer = original_feature_engineer
        self.pca = None
    
    def create_statistical_features(self, df):
        """Create statistical features for a single sample"""
        print("Creating statistical features for inference...")
        
        # List of all value columns to process
        value_cols = ['min value received', 'max value received ', 'avg val received', 
                     'min val sent', 'avg val sent', 'total ether received', 'total ether balance']
        
        # Process only columns that exist in the dataframe
        existing_cols = [col for col in value_cols if col in df.columns]
        
        # For each value column, create statistical features
        for col in existing_cols:
            # Since we have only one sample, we'll use reasonable defaults
            df[f'{col}_skew'] = 0
            df[f'{col}_kurtosis'] = 0
            df[f'{col}_cv'] = 0
            df[f'{col}_q25'] = df[col].iloc[0] * 0.75  # Approximation
            df[f'{col}_q75'] = df[col].iloc[0] * 1.25  # Approximation
            df[f'{col}_iqr'] = df[f'{col}_q75'] - df[f'{col}_q25']
            df[f'{col}_outlier_low'] = 0
            df[f'{col}_outlier_high'] = 0
            df[f'{col}_percentile'] = 0.5  # Middle percentile

            # Log transformations if values are positive
            if df[col].iloc[0] > 0:
                df[f'{col}_log'] = np.log1p(df[col])
                df[f'{col}_sqrt'] = np.sqrt(df[col])
        
        # Create ratio features with safe division
        df['sent_received_ratio'] = df['avg val sent'] / (df['avg val received'] + 1e-8)
        df['balance_received_ratio'] = df['total ether balance'] / (df['total ether received'] + 1e-8)
        df['min_max_received_ratio'] = df['min value received'] / (df['max value received '] + 1e-8)
        df['min_max_sent_ratio'] = df['min val sent'] / (df['avg val sent'] + 1e-8)
        
        # Transaction pattern features
        df['unique_addr_tx_ratio'] = df['Unique Received From Addresses'] / (df['total transactions (including tnx to create contract'] + 1)
        df['time_efficiency'] = df['total transactions (including tnx to create contract'] / (df['Time Diff between first and last (Mins)'] + 1)
        df['addr_diversity_score'] = df['Unique Received From Addresses'] / np.sqrt(df['total transactions (including tnx to create contract'] + 1)
        
        # Temporal features
        df['avg_tx_interval'] = (df['Avg min between sent tnx'] + df['Avg min between received tnx']) / 2
        df['tx_frequency'] = 1 / (df['avg_tx_interval'] + 1)
        df['value_velocity'] = df['total ether received'] / (df['Time Diff between first and last (Mins)'] + 1)
        df['tx_intensity'] = df['total transactions (including tnx to create contract'] / (df['Time Diff between first and last (Mins)'] + 1)
        
        # Behavioral flags - use threshold-based approach
        df['high_value_flag'] = (df['max value received '] > 1.0).astype(int)  # Threshold of 1 ETH
        df['low_activity_flag'] = (df['total transactions (including tnx to create contract'] < 5).astype(int)
        df['short_lifespan_flag'] = (df['Time Diff between first and last (Mins)'] < 1440).astype(int)  # 24 hours
        df['suspicious_balance_flag'] = (df['total ether balance'] < df['total ether received'] * 0.1).astype(int)
        
        # Clean infinite values
        df = df.replace([np.inf, -np.inf], 0)
        
        return df
    
    def create_clustering_features(self, df):
        """Create clustering features for a single sample"""
        print("Creating clustering features for inference...")
        
        # For a single sample, we can't do k-means clustering with n_clusters > 1
        # So we'll use default values or pre-computed centroids if available
        
        # Add cluster assignment (default to cluster 0)
        df['kmeans_cluster'] = 0
        
        # Add distance metrics (set to defaults)
        df['min_cluster_distance'] = 0
        df['max_cluster_distance'] = 0
        df['avg_cluster_distance'] = 0
        df['cluster_distance_std'] = 0
        
        # DBSCAN clustering (default as not an outlier)
        df['dbscan_cluster'] = 0
        df['is_dbscan_outlier'] = 0
        
        # PCA features (set to zeros as we can't do PCA transformation)
        for i in range(10):  # Assuming 10 PCA components
            df[f'pca_component_{i}'] = 0
        
        return df
    
    def create_interaction_features(self, df):
        """Create interaction features for a single sample"""
        print("Creating interaction features for inference...")

        # Value-based interactions
        df['value_time_interaction'] = df['avg val received'] * df['Time Diff between first and last (Mins)']
        df['frequency_value_interaction'] = df['tx_frequency'] * df['avg val received']
        df['diversity_value_interaction'] = df['Unique Received From Addresses'] * df['total ether received']
        df['activity_balance_interaction'] = df['total transactions (including tnx to create contract'] * df['total ether balance']
        
        # Complex interactions
        df['efficiency_diversity'] = df['time_efficiency'] * df['addr_diversity_score']
        df['velocity_intensity'] = df['value_velocity'] * df['tx_intensity']
        df['balance_activity_ratio'] = (df['total ether balance'] * df['total transactions (including tnx to create contract']) / (df['total ether received'] + 1e-8)
        
        # Risk score combinations
        df['risk_composite'] = (
            df['high_value_flag'] * 0.3 +
            df['suspicious_balance_flag'] * 0.4 +
            df['is_dbscan_outlier'] * 0.3
        )
        
        return df
    
    def create_domain_specific_features(self, df):
        """Create domain-specific features for fraud detection"""
        print("Creating domain-specific features for inference...")
        
        # Unusual pattern detection
        df['zero_balance_flag'] = (df['total ether balance'] == 0).astype(int)
        df['single_tx_flag'] = (df['total transactions (including tnx to create contract'] == 1).astype(int)
        df['no_sent_tx_flag'] = (df['avg val sent'] == 0).astype(int)
        
        # Value pattern analysis
        df['received_sent_imbalance'] = abs(df['total ether received'] - df['avg val sent'] * df['total transactions (including tnx to create contract']) / (df['total ether received'] + 1e-8)
        
        # Temporal anomalies
        df['instant_activity_flag'] = (df['Time Diff between first and last (Mins)'] == 0).astype(int)
        df['burst_activity_flag'] = ((df['total transactions (including tnx to create contract'] > 10) & 
                                   (df['Time Diff between first and last (Mins)'] < 60)).astype(int)
        
        return df
    
    def engineer_features(self, df):
        """Main feature engineering pipeline for inference"""
        print("Starting feature engineering for inference...")
        
        try:
            df = self.create_statistical_features(df)
        except Exception as e:
            print(f"Error creating statistical features: {e}")
        
        try:
            df = self.create_clustering_features(df)
        except Exception as e:
            print(f"Error creating clustering features: {e}")
        
        try:
            df = self.create_interaction_features(df)
        except Exception as e:
            print(f"Error creating interaction features: {e}")
        
        try:
            df = self.create_domain_specific_features(df)
        except Exception as e:
            print(f"Error creating domain-specific features: {e}")
        
        # Clean the dataframe - replace NaN, inf with 0
        df = df.replace([np.inf, -np.inf, np.nan], 0)
        
        return df

class TrainedFraudDetector:
    
    def __init__(self, model_path="result/enhanced_fraud_detection_model.pkl"):
        self.model_path = model_path
        self.complete_model = None
        self.inference_feature_engineer = None
        
    def load_models(self):
        try:
            if not os.path.exists(self.model_path):
                print(f"Model file not found: {self.model_path}")
                return False
                
            print("Loading fraud detection model...")
            self.complete_model = joblib.load(self.model_path)
            
            perf = self.complete_model.get('performance', {})
            print(f"Model loaded. Type: {perf.get('model_type', 'Unknown')}")
            print(f"F1={perf.get('f1_score', 0):.4f}, AUC={perf.get('auc', 0):.4f}")
            print(f"Precision={perf.get('precision', 0):.4f}, Recall={perf.get('recall', 0):.4f}")
            
            # Initialize the inference feature engineer
            original_feature_engineer = self.complete_model.get('feature_engineer')
            self.inference_feature_engineer = InferenceFeatureEngineering(original_feature_engineer)
            
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            traceback.print_exc()
            return False
    
    def _extract_feature_vector(self, df, feature_names):
        """Extract features in the correct order with fallback to zeros"""
        feature_values = []
        for feature_name in feature_names:
            if feature_name in df.columns:
                feature_values.append(df[feature_name].iloc[0])
            else:
                print(f"Warning: Feature {feature_name} not found in input data")
                feature_values.append(0)  # Use 0 as default
        
        return np.array([feature_values])
    
    def _apply_model_transformations(self, X, fallback_to_raw=True):
        """Apply scaling and feature selection from the model"""
        try:
            # Apply scaling if available
            scaler = self.complete_model.get('scaler')
            if scaler:
                X = scaler.transform(X)
            
            # Apply feature selection if available
            feature_selector = self.complete_model.get('feature_selector')
            if feature_selector:
                # Apply the multi-stage feature selection
                variance_selector = feature_selector.get('variance')
                kbest_selector = feature_selector.get('kbest')
                rf_selector = feature_selector.get('rf')
                
                if variance_selector and kbest_selector and rf_selector:
                    X = variance_selector.transform(X)
                    X = kbest_selector.transform(X)
                    X = rf_selector.transform(X)
            
            return X
            
        except Exception as e:
            print(f"Error applying transformations: {e}")
            traceback.print_exc()
            
            if fallback_to_raw:
                print("Using raw features as fallback")
                return X
            else:
                raise e
    
    def predict_single_address(self, features_dict):
        """
        Apply feature engineering and make predictions for a single address
        with robust error handling and fallbacks
        """
        if self.complete_model is None:
            raise Exception("Model not loaded")

        ensemble_model = self.complete_model.get('ensemble_model')
        feature_names = self.complete_model.get('feature_names', [])
        
        if not ensemble_model:
            raise Exception("Ensemble model not found in loaded model")
        
        # Step 1: Create DataFrame from features
        df = pd.DataFrame([features_dict])
        print(f"Input dataframe has {len(df.columns)} columns")
        
        # Step 2: Apply feature engineering for inference
        try:
            print("Applying inference feature engineering...")
            df = self.inference_feature_engineer.engineer_features(df)
            print(f"After feature engineering: {len(df.columns)} columns")
        except Exception as e:
            print(f"Feature engineering failed: {e}")
            traceback.print_exc()
            print("Using basic features only")
            # Continue with basic features only
        
        # Step 3: Extract feature vector in correct order
        X = self._extract_feature_vector(df, feature_names)
        print(f"Extracted feature vector shape: {X.shape}")
        
        # Step 4: Apply transformations (scaling, feature selection)
        try:
            X_transformed = self._apply_model_transformations(X)
            print(f"Transformed feature vector shape: {X_transformed.shape}")
        except Exception as e:
            print(f"Transformation failed: {e}")
            traceback.print_exc()
            X_transformed = X
            print("Using untransformed features")
        
        # Step 5: Make prediction with ensemble model
        try:
            prediction = ensemble_model.predict(X_transformed)[0]
            probability = ensemble_model.predict_proba(X_transformed)[0][1]
        except Exception as e:
            print(f"Ensemble prediction failed: {e}")
            traceback.print_exc()
            
            # Fallback: Try individual models
            print("Trying individual models as fallback...")
            individual_models = self.complete_model.get('individual_models', {})
            
            if individual_models:
                # Find best performing model as fallback
                best_model_name = None
                best_performance = 0
                
                for name, perf in self.complete_model.get('individual_performance', {}).items():
                    if perf.get('f1', 0) > best_performance and name in individual_models:
                        best_performance = perf.get('f1', 0)
                        best_model_name = name
                
                if best_model_name and best_model_name in individual_models:
                    model = individual_models[best_model_name]
                    prediction = model.predict(X_transformed)[0]
                    probability = model.predict_proba(X_transformed)[0][1]
                    print(f"Used fallback model: {best_model_name}")
                else:
                    # Last resort
                    prediction = 0
                    probability = 0.1
                    print("Warning: Using default prediction (no model worked)")
            else:
                # Default values if no models work
                prediction = 0
                probability = 0.1
                print("No individual models available, using default prediction")
        
        # Determine risk level based on probability
        if probability > 0.7:
            risk_level = 'HIGH'
            confidence = 'High'
        elif probability > 0.3:
            risk_level = 'MEDIUM'
            confidence = 'Medium'
        else:
            risk_level = 'LOW'
            confidence = 'High'
        
        # Create result dictionary
        result = {
            'address': features_dict.get('address', 'Unknown'),
            'prediction': int(prediction),
            'probability': float(probability),
            'risk_level': risk_level,
            'confidence': confidence,
            'model_used': self.complete_model.get('performance', {}).get('model_type', 'Ensemble Model'),
            'timestamp': datetime.now().isoformat()
        }
        
        return result

class EthereumAnalyzer:
    
    def __init__(self, api_key=None):
        self.api_key = api_key or "YourAPIKey"
        self.session = requests.Session()
        
    def make_api_request(self, params):
        try:
            params['apikey'] = self.api_key
            time.sleep(RATE_LIMIT_DELAY) 
            
            response = self.session.get(ETHERSCAN_BASE_URL, params=params)
            data = response.json()
            
            if data.get('status') == '1':
                return data.get('result', [])
            else:
                error_msg = data.get('message', 'Unknown error')
                print(f"API Error: {error_msg}")
                return []
                
        except Exception as e:
            print(f"Request failed: {e}")
            return []
    
    def get_transaction_history(self, address, limit=1000):
        print(f"Getting transaction history for {address}...")
        
        params = {
            'module': 'account',
            'action': 'txlist',
            'address': address,
            'startblock': 0,
            'endblock': 99999999,
            'page': 1,
            'offset': limit,
            'sort': 'desc'
        }
        
        return self.make_api_request(params)
    
    def get_internal_transactions(self, address, limit=1000):
        print(f"Getting internal transactions for {address}...")
        
        params = {
            'module': 'account',
            'action': 'txlistinternal',
            'address': address,
            'startblock': 0,
            'endblock': 99999999,
            'page': 1,
            'offset': limit,
            'sort': 'desc'
        }
        
        return self.make_api_request(params)
    
    def get_balance(self, address):
        print(f"Getting balance for {address}...")
        
        params = {
            'module': 'account',
            'action': 'balance',
            'address': address,
            'tag': 'latest'
        }
        
        result = self.make_api_request(params)
        if result:
            balance_wei = int(result) if isinstance(result, str) else 0
            balance_eth = balance_wei / (10**18)
            return balance_eth
        return 0
    
    def calculate_features(self, address):
        print(f"ANALYZING BLOCKCHAIN DATA FOR: {address}")
        print("="*60)

        normal_txs = self.get_transaction_history(address, 1000)
        internal_txs = self.get_internal_transactions(address, 1000)
        balance = self.get_balance(address)
        
        if not normal_txs and not internal_txs:
            print("No transaction data found!")
            return None

        all_txs = normal_txs + internal_txs

        sent_txs = []
        received_txs = []
        
        for tx in all_txs:
            tx_from = tx.get('from', '').lower()
            tx_to = tx.get('to', '').lower()
            address_lower = address.lower()
            
            if tx_from == address_lower:
                sent_txs.append(tx)
            if tx_to == address_lower:
                received_txs.append(tx)
        
        print(f"Found {len(all_txs)} total transactions")
        print(f"Sent: {len(sent_txs)}")
        print(f"Received: {len(received_txs)}")

        # Initialize all features that the model expects
        features = {
            'address': address,
            'total transactions (including tnx to create contract': len(all_txs),
            'total ether balance': balance,
            'Unique Received From Addresses': 0,
            'min value received': 0,
            'max value received ': 0,  # Note the space in the column name
            'avg val received': 0,
            'min val sent': 0,
            'avg val sent': 0,
            'Avg min between sent tnx': 0,
            'Avg min between received tnx': 0,
            'Time Diff between first and last (Mins)': 0,
            'total ether received': 0
        }

        # Calculate time-based features
        if len(sent_txs) > 1:
            sent_intervals = []
            sorted_sent = sorted(sent_txs, key=lambda x: int(x['timeStamp']))
            for i in range(1, len(sorted_sent)):
                time_diff = int(sorted_sent[i]['timeStamp']) - int(sorted_sent[i-1]['timeStamp'])
                sent_intervals.append(time_diff / 60)
            features['Avg min between sent tnx'] = mean(sent_intervals) if sent_intervals else 0
        
        if len(received_txs) > 1:
            received_intervals = []
            sorted_received = sorted(received_txs, key=lambda x: int(x['timeStamp']))
            for i in range(1, len(sorted_received)):
                time_diff = int(sorted_received[i]['timeStamp']) - int(sorted_received[i-1]['timeStamp'])
                received_intervals.append(time_diff / 60)
            features['Avg min between received tnx'] = mean(received_intervals) if received_intervals else 0

        if all_txs:
            timestamps = [int(tx['timeStamp']) for tx in all_txs]
            first_tx = min(timestamps)
            last_tx = max(timestamps)
            features['Time Diff between first and last (Mins)'] = (last_tx - first_tx) / 60

        # Calculate unique senders
        unique_senders = set()
        for tx in received_txs:
            unique_senders.add(tx['from'].lower())
        features['Unique Received From Addresses'] = len(unique_senders)

        # Calculate value-based features
        if received_txs:
            received_values = []
            for tx in received_txs:
                value_wei = int(tx['value']) if tx['value'] else 0
                value_eth = value_wei / (10**18)
                received_values.append(value_eth)
            
            features['min value received'] = min(received_values) if received_values else 0
            features['max value received '] = max(received_values) if received_values else 0
            features['avg val received'] = mean(received_values) if received_values else 0
            features['total ether received'] = sum(received_values)
        
        if sent_txs:
            sent_values = []
            for tx in sent_txs:
                value_wei = int(tx['value']) if tx['value'] else 0
                value_eth = value_wei / (10**18)
                sent_values.append(value_eth)
            
            features['min val sent'] = min(sent_values) if sent_values else 0
            features['avg val sent'] = mean(sent_values) if sent_values else 0

        print(f"\nBLOCKCHAIN ANALYSIS SUMMARY:")
        print(f"Account age: {features['Time Diff between first and last (Mins)']/60/24:.1f} days")
        print(f"Current balance: {balance:.4f} ETH")
        print(f"Total received: {features['total ether received']:.4f} ETH")
        print(f"Total transactions: {len(all_txs)}")
        print(f"Unique senders: {len(unique_senders)}")
        print(f"Average sending interval: {features['Avg min between sent tnx']:.1f} minutes")
        print(f"Average receiving interval: {features['Avg min between received tnx']:.1f} minutes")
        
        return features

class LLMAnalyzer:
    
    def __init__(self, model_name="google/gemma-2-2b-it"):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.is_cpu_only = False
        
    def load_model(self):
        print(f"Loading LLM model: {self.model_name}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            try:
                print("Attempting to load model with GPU support...")
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    low_cpu_mem_usage=True
                )
                print("Model loaded successfully with GPU support")
            except Exception as gpu_error:
                print(f"Could not load model with GPU: {gpu_error}")
                print("Attempting to load model in CPU-only mode...")
                
                import os
                os.environ["PYTORCH_TRITON"] = "0"
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
                
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float32,
                    device_map="cpu",
                    low_cpu_mem_usage=True
                )
                self.is_cpu_only = True
                print("Model loaded successfully in CPU-only mode")
            
            return True
            
        except Exception as e:
            print(f"Error loading LLM model: {e}")
            return False
    
    def generate_analysis(self, features, prediction_result):
        if self.model is None or self.tokenizer is None:
            raise Exception("LLM model not loaded")
        
        prompt = self._create_prompt(features, prediction_result)
        
        try:
            device = "cpu" if self.is_cpu_only else self.model.device
            inputs = self.tokenizer(prompt, return_tensors="pt").to(device)
            
            print("Generating AI analysis...")
            with torch.no_grad():
                try:
                    generation_params = {
                        "max_new_tokens": 350,
                        "do_sample": True,
                        "temperature": 0.7,
                        "top_p": 0.95,
                    }
                    
                    if self.is_cpu_only:
                        import signal
                        class TimeoutException(Exception): pass
                        
                        def timeout_handler(signum, frame):
                            raise TimeoutException("Analysis generation timed out")
                        
                        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
                        signal.alarm(60)
                    
                    try:
                        outputs = self.model.generate(
                            inputs["input_ids"],
                            **generation_params
                        )
                        
                        if self.is_cpu_only:
                            signal.alarm(0)
                            signal.signal(signal.SIGALRM, old_handler)
                        
                        analysis = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                        
                    except TimeoutException:
                        if self.is_cpu_only:
                            signal.alarm(0)
                            signal.signal(signal.SIGALRM, old_handler)
                        return self._generate_fallback_analysis(features, prediction_result)
                    
                    del outputs, inputs
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    gc.collect()
                    
                    return analysis.strip()
                    
                except Exception as e:
                    print(f"Error generating analysis: {e}")
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    gc.collect()
                    
                    return self._generate_fallback_analysis(features, prediction_result)
        
        except Exception as e:
            print(f"Unexpected error: {e}")
            return self._generate_fallback_analysis(features, prediction_result)
    
    def _generate_fallback_analysis(self, features, prediction_result):
        print("Using fallback analysis method")
        
        risk_level = prediction_result.get('risk_level', 'UNKNOWN')
        probability = prediction_result.get('probability', 0)
        address = prediction_result.get('address', 'Unknown')
        
        account_age_days = features.get('Time Diff between first and last (Mins)', 0) / 60 / 24
        total_txs = features.get('total transactions (including tnx to create contract', 0)
        unique_senders = features.get('Unique Received From Addresses', 0)
        
        if probability < 0.3:
            return f"""Wallet address {address} is assessed as LOW risk with a fraud probability of only {probability*100:.2f}%.

✅ Positive indicators:
• Transactions occur regularly and reasonably
• The number of sending addresses ({unique_senders}) is proportional to the total transactions
• Activity history over the past {account_age_days:.1f} days shows no unusual patterns

💡 Recommendations:
• Continue using this wallet for normal transactions
• Maintain basic security measures such as two-factor authentication
• Periodically check transaction history for anomalies

This is a highly reliable and safe wallet to use."""
        elif probability < 0.7:
            return f"""Wallet address {address} is assessed as MEDIUM risk with a fraud probability of {probability*100:.2f}%.

⚠️ Notable indicators:
• Some transaction patterns are not entirely consistent
• The ratio between senders ({unique_senders}) and total transactions ({total_txs}) needs closer examination
• Activity over the past {account_age_days:.1f} days has some points that require further monitoring

💡 Recommendations:
• Exercise caution when using this wallet for high-value transactions
• Thoroughly verify transaction partners before sending funds
• Monitor the wallet's activity in the coming period
• Consider checking additional information from other sources

Caution is advised when interacting with this address."""
        else:
            return f"""⚠️ SERIOUS WARNING ⚠️
Wallet address {address} is assessed as HIGH risk with a fraud probability of {probability*100:.2f}%.

🚨 Danger signs:
• Transaction patterns show clear signs of suspicious activity
• Significant discrepancy between senders and receivers
• Unusual transaction timing and values
• Fraud behavioral indicators detected by AI model

💡 Urgent recommendations:
• DO NOT send money or valuable assets to this address
• Report this address to the transaction platform if possible
• If you have transacted with this address, check your transactions immediately
• Consider transferring assets from your wallet to a new one if you have interacted with this address

This is an address highly likely to be associated with fraudulent activity. Act now to protect your assets."""
    
    def _create_prompt(self, features, prediction_result):
        address = prediction_result.get('address', 'Unknown')
        risk_level = prediction_result.get('risk_level', 'UNKNOWN')
        probability = prediction_result.get('probability', 0)
        prediction = prediction_result.get('prediction', 0)
        
        account_age_mins = features.get('Time Diff between first and last (Mins)', 0)
        account_age_days = account_age_mins / 60 / 24 if account_age_mins else 0
        balance = features.get('total ether balance', 0)
        total_received = features.get('total ether received', 0)
        total_txs = features.get('total transactions (including tnx to create contract', 0)
        unique_senders = features.get('Unique Received From Addresses', 0)
        avg_sent_interval = features.get('Avg min between sent tnx', 0)
        avg_received_interval = features.get('Avg min between received tnx', 0)
        min_val_sent = features.get('min val sent', 0)
        avg_val_sent = features.get('avg val sent', 0)
        min_val_received = features.get('min value received', 0)
        max_val_received = features.get('max value received ', 0)
        avg_val_received = features.get('avg val received', 0)
        
        tx_frequency = total_txs / max(account_age_days, 1) if account_age_days > 0 else 0
        sender_to_tx_ratio = unique_senders / max(total_txs, 1) if total_txs > 0 else 0
        sent_received_interval_ratio = avg_sent_interval / max(avg_received_interval, 1) if avg_received_interval > 0 else 0
        
        prompt = f"""<start_of_turn>user
You are a blockchain security expert specializing in evaluating Ethereum wallets for fraud or suspicious activity.
You've just analyzed the Ethereum wallet address {address} using an advanced fraud detection model.

Here are the analysis results and key metrics:
- Risk level: {risk_level}
- Fraud probability: {probability:.4f} ({probability*100:.2f}%)
- Prediction: {"FRAUDULENT" if prediction == 1 else "NORMAL"}

Blockchain data:
- Account age: {account_age_days:.2f} days
- Current ETH balance: {balance:.4f} ETH
- Total ETH received: {total_received:.4f} ETH
- Total transactions: {total_txs}
- Number of different senders: {unique_senders}
- Average time between sent transactions: {avg_sent_interval:.1f} minutes
- Average time between received transactions: {avg_received_interval:.1f} minutes
- Minimum value sent: {min_val_sent:.6f} ETH
- Average value sent: {avg_val_sent:.6f} ETH
- Minimum value received: {min_val_received:.6f} ETH
- Maximum value received: {max_val_received:.6f} ETH
- Average value received: {avg_val_received:.6f} ETH

Derived metrics:
- Transaction frequency: {tx_frequency:.2f} transactions/day
- Ratio of different senders to total transactions: {sender_to_tx_ratio:.2f}
- Ratio of time between sends and receives: {sent_received_interval_ratio:.2f}

"""

        if probability < 0.3:
            prompt += """
This wallet appears to have a LOW risk level. Create a brief analysis report in English:
1. Explain why this wallet appears safe based on the data
2. Identify positive patterns in the transaction history
3. Provide 1-2 suggestions for users to maintain good security practices
4. Use a positive, reassuring tone
"""
        elif probability < 0.7:
            prompt += """
This wallet has a MEDIUM risk level. Create a brief analysis report in English:
1. Highlight specific metrics of moderate concern
2. Explain potential warning signs in the transaction patterns
3. Provide 2-3 specific recommendations for caution and further verification
4. Use a balanced, cautious tone without causing alarm
"""
        else:
            prompt += """
This wallet has a HIGH risk level with strong fraud indicators. Create a brief analysis report in English:
1. Clearly identify concerning patterns and red flags
2. Explain which specific metrics indicate fraudulent activity
3. Provide 2-3 urgent recommendations to protect assets and minimize risk
4. Use a serious, warning tone appropriate for a high-risk situation
"""

        prompt += """
Your response should be concise (about 150-200 words), well-structured with bullet points where appropriate, and written in English for a non-technical reader. Focus on practical insights and actionable advice.
<end_of_turn>

<start_of_turn>model
"""
        return prompt

print("Initializing Blockchain Fraud Detection API...")
detector = TrainedFraudDetector()
analyzer = EthereumAnalyzer(ETHERSCAN_API_KEY)

model_loaded = detector.load_models()
if not model_loaded:
    print("Could not load model!")
    exit(1)

print("Loading LLM AI model for advanced analysis...")
llm_analyzer = LLMAnalyzer()
llm_model_loaded = llm_analyzer.load_model()
if not llm_model_loaded:
    print("Warning: LLM model not loaded. AI analysis will not be available.")

# API Routes
@app.route('/', methods=['GET'])
def home():
    # Get actual performance metrics from the loaded model
    perf = detector.complete_model.get('performance', {})
    model_type = perf.get('model_type', 'Ensemble Model')
    f1_score = perf.get('f1_score', 0)
    auc = perf.get('auc', 0)
    
    return jsonify({
        "api_name": "Advanced Ethereum Blockchain Fraud Detection API",
        "description": "AI-powered fraud detection for Ethereum addresses using ensemble methods",
        "usage": "POST /analyze with JSON payload {\"wallet_address\": \"0x...\"}", 
        "model": f"{model_type} (F1: {f1_score*100:.2f}%, AUC: {auc*100:.2f}%)",
        "data_source": "Live Ethereum Blockchain via Etherscan API",
        "llm_model": llm_analyzer.model_name if llm_model_loaded else "Not available",
        "response_format": "JSON"
    })

@app.route('/analyze', methods=['POST'])
def analyze_address():
    try:
        data = request.json
        wallet_address = data.get('wallet_address', '').strip()
        
        if not wallet_address:
            return jsonify({'error': 'Wallet address is required'}), 400

        if not wallet_address.startswith('0x') or len(wallet_address) != 42:
            return jsonify({'error': 'Invalid Ethereum address format'}), 400

        if analyzer.api_key == "YourAPIKey":
            return jsonify({
                'error': 'Etherscan API key not configured. Get a free key from https://etherscan.io/apis'
            }), 400
        
        print(f"\n{'='*60}")
        print(f"STARTING BLOCKCHAIN ANALYSIS")
        print(f"Address: {wallet_address}")
        print(f"Time: {datetime.now()}")
        print(f"{'='*60}")

        features = analyzer.calculate_features(wallet_address)
        
        if features is None:
            return jsonify({
                'error': 'Could not retrieve blockchain data. Address may have no transactions or API limit reached.'
            }), 400

        print(f"\nRUNNING AI PREDICTION...")
        result = detector.predict_single_address(features)
        
        # Generate LLM analysis
        llm_analysis = ""
        if llm_model_loaded:
            print(f"\nGENERATING LLM ANALYSIS...")
            try:
                llm_analysis = llm_analyzer.generate_analysis(features, result)
                print(f"LLM analysis generated successfully")
            except Exception as e:
                print(f"Error generating LLM analysis: {e}")
                llm_analysis = "Could not generate AI analysis due to a technical error."
        else:
            print(f"Skipping LLM analysis - model not loaded")
            llm_analysis = "AI analysis not available - model not loaded."
        
        # Calculate account age in days
        account_age_mins = features.get('Time Diff between first and last (Mins)', 0)
        account_age_days = round(account_age_mins / 60 / 24, 1) if account_age_mins else 0
        
        # Get model performance metrics
        perf = detector.complete_model.get('performance', {})
        model_type = perf.get('model_type', 'Ensemble Model')
        
        # Create standardized JSON response
        response = {
            "address": wallet_address,
            "risk_level": result.get('risk_level', 'UNKNOWN'),
            "fraud_probability": round(result.get('probability', 0) * 100, 2),  # Convert to percentage
            "prediction": "FRAUDULENT" if result.get('prediction', 0) == 1 else "NORMAL",
            "confidence": result.get('confidence', 'Unknown'),
            "model_used": model_type,
            "data_source": "Live Blockchain (Etherscan)",
            "account_age": f"{account_age_days} days",
            "current_balance": f"{features.get('total ether balance', 0):.4f} ETH",
            "total_received": f"{features.get('total ether received', 0):.4f} ETH", 
            "total_transactions": features.get('total transactions (including tnx to create contract', 0),
            "unique_senders": features.get('Unique Received From Addresses', 0),
            "avg_send_interval": f"{features.get('Avg min between sent tnx', 0):.1f} minutes",
            "avg_receive_interval": f"{features.get('Avg min between received tnx', 0):.1f} minutes",
            "summarize": llm_analysis.strip()
        }
        
        print(f"\nFINAL RESULTS:")
        print(f"Risk Level: {response['risk_level']}")
        print(f"Fraud Probability: {response['fraud_probability']}%")
        print(f"Confidence: {response['confidence']}")
        print(f"{'='*60}")
        
        return jsonify(response)
        
    except Exception as e:
        print(f"Analysis failed: {e}")
        traceback.print_exc()
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/model-info', methods=['GET'])
def model_info():
    try:
        # Get detailed model information
        perf = detector.complete_model.get('performance', {})
        individual_perf = detector.complete_model.get('individual_performance', {})
        best_params = detector.complete_model.get('best_params', {})
        
        info = {
            'model_type': perf.get('model_type', 'Ensemble Model'),
            'performance': {
                'accuracy': perf.get('accuracy', 0),
                'f1_score': perf.get('f1_score', 0),
                'precision': perf.get('precision', 0),
                'recall': perf.get('recall', 0),
                'auc': perf.get('auc', 0)
            },
            'individual_models': {
                name: {'f1': details.get('f1', 0), 'auc': details.get('auc', 0)}
                for name, details in individual_perf.items()
            },
            'features_analyzed': len(detector.complete_model.get('feature_names', [])),
            'feature_engineering': 'AdvancedFeatureEngineering with statistical, clustering, interaction, and domain-specific features',
            'training_date': detector.complete_model.get('training_date', 'N/A'),
            'version': detector.complete_model.get('version', 'N/A'),
            'api_integration': 'Etherscan API',
            'rate_limit': '5 requests/second (free tier)',
            'llm_model': llm_analyzer.model_name if llm_model_loaded else 'Not loaded',
            'response_format': 'Standardized JSON with comprehensive metrics'
        }
        
        return jsonify(info)
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\nADVANCED BLOCKCHAIN FRAUD DETECTION API")
    print("="*60)
    
    # Get model performance metrics for display
    perf = detector.complete_model.get('performance', {}) if detector.complete_model else {}
    model_type = perf.get('model_type', 'Ensemble Model')
    f1_score = perf.get('f1_score', 0) 
    auc = perf.get('auc', 0)
    
    print(f"Data Source: Live Ethereum Blockchain")
    print(f"Model: {model_type}")
    print(f"Performance: F1={f1_score:.4f} ({f1_score*100:.2f}%), AUC={auc:.4f} ({auc*100:.2f}%)")
    print(f"LLM: {llm_analyzer.model_name}" if llm_model_loaded else "LLM: Not loaded")
    print(f"API: Etherscan Integration")
    print(f"Output: Standardized JSON with comprehensive metrics")
    
    if ETHERSCAN_API_KEY == "YourAPIKey":
        print("\nWARNING: Please set your Etherscan API key!")
    
    print("\nServer starting at http://localhost:5000")
    print("Ready to detect blockchain fraud with advanced ensemble methods!")
    
    app.run(host='0.0.0.0', port=5000, debug=True)