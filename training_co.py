"""
Complete ASR Training Pipeline - 20-Core Optimized
Handles: MFCC caching, data loading, model training, evaluation
"""

import os
import pandas as pd
import numpy as np
import librosa
import tensorflow as tf
import tensorflow.keras.backend as K
from tqdm import tqdm
import time
import matplotlib.pyplot as plt
import json
from datetime import datetime
from sklearn.model_selection import train_test_split
import edit_distance as ed
from multiprocessing import Pool, cpu_count

from model.configs import SR, device_name, UNQ_CHARS, INPUT_DIM, MODEL_NAME, NUM_UNQ_CHARS
from model.utils import clean_single_wav, gen_mfcc, batchify
from model.model import get_model  # Your original model


# ============================================================================
# STEP 1: METADATA VERIFICATION
# ============================================================================

def verify_metadata(base_dir, audio_dir, csv_filename):
    """Verify metadata file exists and check audio files"""
    print("\n" + "="*70)
    print("STEP 1: VERIFYING METADATA AND AUDIO FILES")
    print("="*70)
    
    csv_path = os.path.join(base_dir, csv_filename)
    
    if not os.path.exists(csv_path):
        print(f" Error: {csv_path} not found!")
        return None
    
    if not os.path.exists(audio_dir):
        print(f" Error: {audio_dir} not found!")
        return None
    
    print(f" Metadata file: {csv_path}")
    print(f" Audio directory: {audio_dir}")
    
    df = pd.read_csv(csv_path)
    print(f"   Total rows in CSV: {len(df)}")
    
    print("\n🔍 Verifying audio files exist...")
    valid_count = 0
    missing_count = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        fname = os.path.splitext(row['file'])[0]
        audio_path = os.path.join(audio_dir, f"{fname}.flac")
        
        if os.path.exists(audio_path):
            valid_count += 1
        else:
            missing_count += 1
    
    print(f"\n Verification Results:")
    print(f"    Valid audio files: {valid_count:,}")
    print(f"    Missing audio files: {missing_count:,}")
    
    if valid_count == 0:
        return None
    
    print(f"\n Using metadata: {csv_path}\n")
    return csv_path


# ============================================================================
# STEP 2: PARALLEL MFCC GENERATION
# ============================================================================

def process_single_audio(args):
    """Process a single audio file"""
    fname, audio_dir, cache_path, sr = args
    
    cache_file = os.path.join(cache_path, f"{fname}.npy")
    
    if os.path.exists(cache_file):
        return ('skipped', fname, None)
    
    audio_path = os.path.join(audio_dir, f"{fname}.flac")
    
    try:
        wav, _ = librosa.load(audio_path, sr=sr)
        wav = clean_single_wav(wav)
        mfcc = gen_mfcc(wav)
        np.save(cache_file, mfcc)
        return ('success', fname, None)
    except Exception as e:
        return ('failed', fname, str(e))


def generate_mfcc_cache_parallel(audio_dir, metadata_csv, cache_dir="mfcc_cache", 
                                 num_workers=None):
    """Generate MFCC cache using parallel processing"""
    print("\n" + "="*70)
    print("STEP 2: GENERATING MFCC CACHE (PARALLEL MODE)")
    print("="*70)
    
    if num_workers is None:
        num_workers = cpu_count()
    
    print(f" Using {num_workers} parallel workers (ALL CORES)")
    
    cache_path = os.path.abspath(cache_dir)
    os.makedirs(cache_path, exist_ok=True)
    
    df = pd.read_csv(metadata_csv)
    
    print(f" Audio directory: {audio_dir}")
    print(f" Cache directory: {cache_path}")
    print(f" Total files to process: {len(df):,}\n")
    
    file_names = [os.path.splitext(row['file'])[0] for _, row in df.iterrows()]
    process_args = [(fname, audio_dir, cache_path, SR) for fname in file_names]
    
    print("🔄 Processing audio files in parallel...\n")
    
    successful = skipped = failed = 0
    start_time = time.time()
    
    optimal_chunksize = max(1, len(process_args) // (num_workers * 4))
    
    with Pool(processes=num_workers) as pool:
        results = list(tqdm(
            pool.imap_unordered(process_single_audio, process_args, chunksize=optimal_chunksize),
            total=len(process_args),
            desc="MFCC Extraction",
            unit="files"
        ))
    
    for status, fname, error in results:
        if status == 'success':
            successful += 1
        elif status == 'skipped':
            skipped += 1
        elif status == 'failed':
            failed += 1
    
    elapsed_time = time.time() - start_time
    
    print(f"\n{'='*70}")
    print(f" Successful: {successful:,}")
    print(f"  Skipped: {skipped:,}")
    print(f" Failed: {failed:,}")
    print(f"  Total time: {elapsed_time/60:.2f} minutes")
    if (successful + skipped) > 0:
        print(f" Speed: {(successful + skipped)/elapsed_time:.1f} files/second")
    print(f" Cache: {cache_path}\n")
    
    return cache_path


# ============================================================================
# STEP 3: PARALLEL DATA LOADING
# ============================================================================

def load_single_mfcc(args):
    """Load a single MFCC file"""
    fname, text, cache_path = args
    fname_clean = os.path.splitext(fname)[0]
    cache_file = os.path.join(cache_path, f"{fname_clean}.npy")
    
    if os.path.exists(cache_file):
        try:
            mfcc = np.load(cache_file)
            return (mfcc, text, None)
        except Exception as e:
            return (None, None, (fname_clean, str(e)))
    else:
        return (None, None, (fname_clean, "File not found"))


def load_cached_data_fast(metadata_csv, cache_dir="mfcc_cache", 
                          max_samples=None, num_workers=None):
    """Fast loading of cached MFCC data"""
    print("\n" + "="*70)
    print("STEP 3: LOADING CACHED MFCC DATA")
    print("="*70)
    
    df = pd.read_csv(metadata_csv)
    
    if max_samples:
        print(f"⚠️  Loading only {max_samples:,} samples (testing mode)")
        df = df.head(max_samples)
    
    cache_path = os.path.abspath(cache_dir)
    
    if num_workers is None:
        num_workers = cpu_count()
    
    print(f" Cache: {cache_path}")
    print(f" Expected: {len(df):,} samples")
    print(f" Using {num_workers} workers\n")
    
    load_args = [(row['file'], row['text'], cache_path) for _, row in df.iterrows()]
    
    start_time = time.time()
    mfccs = []
    texts = []
    missing = []
    
    optimal_chunksize = max(50, len(load_args) // (num_workers * 4))
    
    with Pool(processes=num_workers) as pool:
        results = list(tqdm(
            pool.imap(load_single_mfcc, load_args, chunksize=optimal_chunksize),
            total=len(load_args),
            desc="Loading MFCC",
            unit="files"
        ))
    
    for mfcc, text, error in results:
        if mfcc is not None:
            mfccs.append(mfcc)
            texts.append(text)
        elif error:
            missing.append(error)
    
    load_time = time.time() - start_time
    
    print(f"\n Loaded: {len(mfccs):,} samples in {load_time:.2f}s ({load_time/60:.2f} min)")
    if len(mfccs) > 0:
        print(f"⚡ Speed: {len(mfccs)/load_time:.1f} files/second")
        print(f"💾 Total: {sum(m.nbytes for m in mfccs) / (1024**3):.2f} GB\n")
    
    return mfccs, texts


# ============================================================================
# STEP 4: TRAINING
# ============================================================================

class TrainingHistory:
    """Store and visualize training metrics"""
    def __init__(self):
        self.train_losses = []
        self.val_losses = []
        self.val_cers = []
        self.epochs = []
        self.train_times = []
    
    def update(self, epoch, train_loss, val_loss, val_cer, epoch_time):
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.val_cers.append(val_cer)
        self.train_times.append(epoch_time)
    
    def plot_curves(self, save_path="training_curves.png"):
        """Plot training curves"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # Loss curves
        axes[0, 0].plot(epochs, self.train_losses, 'b-', label='Train', linewidth=2)
        axes[0, 0].plot(epochs, self.val_losses, 'r-', label='Validation', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('CTC Loss')
        axes[0, 0].set_title('Training & Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # CER curve
        axes[0, 1].plot(epochs, [cer * 100 for cer in self.val_cers], 'g-', linewidth=2)
        min_cer = min(self.val_cers)
        axes[0, 1].axhline(y=min_cer * 100, color='r', linestyle='--', 
                           label=f'Best: {min_cer*100:.2f}%')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('CER (%)')
        axes[0, 1].set_title('Character Error Rate')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Epoch time
        axes[1, 0].plot(epochs, self.train_times, 'm-', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Time (seconds)')
        axes[1, 0].set_title('Training Time per Epoch')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Generalization gap
        gap = [v - t for v, t in zip(self.val_losses, self.train_losses)]
        axes[1, 1].plot(epochs, gap, 'orange', linewidth=2)
        axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Val Loss - Train Loss')
        axes[1, 1].set_title('Generalization Gap')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"📊 Training curves saved: {save_path}")
        plt.close()
    
    def save_metrics(self, save_path="training_metrics.csv"):
        """Save metrics to CSV"""
        df = pd.DataFrame({
            'epoch': self.epochs,
            'train_loss': self.train_losses,
            'val_loss': self.val_losses,
            'val_cer': self.val_cers,
            'epoch_time_sec': self.train_times
        })
        df.to_csv(save_path, index=False)
        print(f" Metrics saved: {save_path}")


def train_model(model, optimizer, train_mfccs, train_texts, 
                val_mfccs, val_texts, epochs=60, batch_size=32,
                save_dir="model_output"):
    """Training loop with comprehensive metrics"""
    
    os.makedirs(save_dir, exist_ok=True)
    
    history = TrainingHistory()
    best_cer = float('inf')
    best_epoch = 0
    patience_counter = 0
    patience = 15
    
    print(f"\n Training: {len(train_mfccs):,} samples")
    print(f" Validation: {len(val_mfccs):,} samples")
    print(f" Batch size: {batch_size}")
    print(f" Batches per epoch: {len(train_mfccs) // batch_size}\n")
    
    with tf.device(device_name):
        for e in range(epochs):
            epoch_start = time.time()
            
            print(f"\n{'='*70}")
            print(f"EPOCH {e+1}/{epochs}")
            print(f"{'='*70}")
            
            # ========== TRAINING ==========
            train_loss = 0
            train_batches = 0
            skipped_batches = 0
            
            indices = np.random.permutation(len(train_mfccs))
            
            for start in tqdm(range(0, len(train_mfccs), batch_size), 
                            desc="Training", unit="batch"):
                end = min(start + batch_size, len(train_mfccs))
                batch_indices = indices[start:end]
                
                batch_mfccs = [train_mfccs[i] for i in batch_indices]
                batch_texts = [train_texts[i] for i in batch_indices]
                
                try:
                    x, target, target_lengths, output_lengths = batchify(
                        batch_mfccs, batch_texts, UNQ_CHARS)
                    
                    with tf.GradientTape() as tape:
                        output = model(x, training=True)
                        
                        # Validate CTC constraints
                        actual_output_len = tf.shape(output)[1]
                        max_target_len = tf.reduce_max(target_lengths)
                        
                        if actual_output_len < max_target_len:
                            skipped_batches += 1
                            continue
                        
                        loss = K.ctc_batch_cost(target, output, output_lengths, target_lengths)
                        loss = tf.reduce_mean(loss)
                    
                    grads = tape.gradient(loss, model.trainable_weights)
                    grads, _ = tf.clip_by_global_norm(grads, 5.0)
                    optimizer.apply_gradients(zip(grads, model.trainable_weights))
                    
                    train_loss += float(loss)
                    train_batches += 1
                    
                except Exception as e:
                    skipped_batches += 1
                    if skipped_batches <= 3:
                        print(f"\n Skipped batch: {str(e)[:80]}")
                    continue
            
            train_loss /= train_batches if train_batches > 0 else 1
            
            if skipped_batches > 0:
                print(f"\n  Skipped {skipped_batches} batches")
            
            # ========== VALIDATION ==========
            val_loss = 0
            val_cer = 0
            val_batches = 0
            total_chars = 0
            val_skipped = 0
            
            for start in tqdm(range(0, len(val_mfccs), batch_size), 
                            desc="Validation", unit="batch"):
                end = min(start + batch_size, len(val_mfccs))
                
                try:
                    x, target, target_lengths, output_lengths = batchify(
                        val_mfccs[start:end], val_texts[start:end], UNQ_CHARS)
                    
                    output = model(x, training=False)
                    
                    actual_output_len = tf.shape(output)[1]
                    max_target_len = tf.reduce_max(target_lengths)
                    
                    if actual_output_len < max_target_len:
                        val_skipped += 1
                        continue
                    
                    loss = K.ctc_batch_cost(target, output, output_lengths, target_lengths)
                    val_loss += float(tf.reduce_mean(loss))
                    val_batches += 1
                    
                    # CER calculation
                    input_len = np.ones(output.shape[0]) * output.shape[1]
                    decoded_indices = K.ctc_decode(
                        output, input_length=input_len, greedy=True
                    )[0][0]
                    
                    target_indices = [sent[sent != 0].tolist() for sent in target]
                    predicted_indices = [sent[sent > 1].numpy().tolist() for sent in decoded_indices]
                    
                    for pred, truth in zip(predicted_indices, target_indices):
                        if len(truth) > 0:
                            sm = ed.SequenceMatcher(pred, truth)
                            val_cer += sm.distance()
                            total_chars += len(truth)
                
                except Exception as e:
                    val_skipped += 1
                    continue
            
            val_loss /= val_batches if val_batches > 0 else 1
            val_cer = (val_cer / total_chars) if total_chars > 0 else 1.0
            epoch_time = time.time() - epoch_start
            
            # Store history
            history.update(e + 1, train_loss, val_loss, val_cer, epoch_time)
            
            # Print summary
            print(f"\n{'-'*70}")
            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            print(f"Val CER: {val_cer*100:.2f}% | Time: {epoch_time:.2f}s")
            print(f"Best CER: {best_cer*100:.2f}% (Epoch {best_epoch})")
            print(f"{'-'*70}")
            
            # Save best model
            if val_cer < best_cer:
                best_cer = val_cer
                best_epoch = e + 1
                patience_counter = 0
                model.save(os.path.join(save_dir, "best_model.h5"))
                print(f"🌟 New best model saved! CER: {best_cer*100:.2f}%")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                print(f"\n⏹️  Early stopping at epoch {e+1}")
                break
            
            # Checkpoint every 10 epochs
            if (e + 1) % 10 == 0:
                model.save(os.path.join(save_dir, f"checkpoint_epoch_{e+1}.h5"))
                print(f"💾 Checkpoint saved")
    
    # Save final model
    model.save(os.path.join(save_dir, "final_model.h5"))
    
    return history, best_cer, best_epoch


def save_report(history, best_cer, best_epoch, config, save_dir):
    """Generate training report"""
    report = f"""
{'='*70}
    ASR TRAINING REPORT
{'='*70}

Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

CONFIGURATION:
{'-'*70}
Total Parameters: {config['total_params']:,}
Training Samples: {config['train_samples']:,}
Validation Samples: {config['val_samples']:,}
Batch Size: {config['batch_size']}

RESULTS:
{'-'*70}
Best Validation CER: {best_cer*100:.2f}%
Best Epoch: {best_epoch}
Final Training Loss: {history.train_losses[-1]:.4f}
Final Validation Loss: {history.val_losses[-1]:.4f}
Total Training Time: {sum(history.train_times)/3600:.2f} hours

CONVERGENCE:
{'-'*70}
Initial CER: {history.val_cers[0]*100:.2f}%
Final CER: {history.val_cers[-1]*100:.2f}%
Improvement: {(history.val_cers[0] - best_cer)*100:.2f} percentage points

{'='*70}
"""
    
    with open(os.path.join(save_dir, 'training_report.txt'), 'w') as f:
        f.write(report)
    
    with open(os.path.join(save_dir, 'training_metrics.json'), 'w') as f:
        json.dump({
            'config': config,
            'history': {
                'train_losses': history.train_losses,
                'val_losses': history.val_losses,
                'val_cers': history.val_cers,
                'epoch_times': history.train_times
            },
            'best_cer': float(best_cer),
            'best_epoch': int(best_epoch)
        }, f, indent=4)
    
    print(report)


# ============================================================================
# MAIN PIPELINE
# ============================================================================

if __name__ == "__main__":
    # Required for Windows multiprocessing
    import multiprocessing
    multiprocessing.freeze_support()
    
    print("\n" + "="*70)
    print("  OPTIMIZED ASR TRAINING PIPELINE")
    print("   20-CORE MAXIMUM PERFORMANCE MODE ")
    print("="*70 + "\n")
    
    # Configure TensorFlow
    tf.config.threading.set_inter_op_parallelism_threads(20)
    tf.config.threading.set_intra_op_parallelism_threads(20)
    print(" TensorFlow configured for 20-core parallel processing\n")
    
    # ========== CONFIGURATION ==========
    BASE_DIR = r"E:\DATASET"
    AUDIO_DIR = os.path.join(BASE_DIR, "nepali_merged")
    CSV_FILE = "metadata_final.csv"
    CACHE_DIR = "mfcc_cache_conformer"
    
    EPOCHS = 60
    BATCH_SIZE = 32
    INITIAL_LR = 0.001
    NUM_WORKERS = 20
    
    TEST_MODE = False
    MAX_SAMPLES = 1000 if TEST_MODE else None
    
    print(f" Base Directory: {BASE_DIR}")
    print(f" Audio Directory: {AUDIO_DIR}")
    print(f" CSV File: {CSV_FILE}")
    print(f" Cache Directory: {CACHE_DIR}\n")
    
    # ========== STEP 1: Verify Metadata ==========
    metadata_path = verify_metadata(BASE_DIR, AUDIO_DIR, CSV_FILE)
    
    if metadata_path is None:
        print("\n Pipeline stopped: metadata verification failed")
        exit(1)
    
    # ========== STEP 2: Generate MFCC Cache ==========
    print(" Using ALL 20 CPU cores for maximum speed!\n")
    
    cache_path = generate_mfcc_cache_parallel(
        audio_dir=AUDIO_DIR,
        metadata_csv=metadata_path,
        cache_dir=CACHE_DIR,
        num_workers=NUM_WORKERS
    )
    
    # ========== STEP 3: Load Cached Data ==========
    mfccs, texts = load_cached_data_fast(
        metadata_csv=metadata_path,
        cache_dir=CACHE_DIR,
        max_samples=MAX_SAMPLES,
        num_workers=NUM_WORKERS
    )
    
    if len(mfccs) == 0:
        print("\n No MFCC data loaded!")
        exit(1)
    
    print("\n" + "="*70)
    print("DATA LOADING COMPLETE - PROCEEDING TO TRAINING")
    print("="*70 + "\n")
    
    # ========== STEP 4: Filter Long Texts ==========
    print("Filtering samples for CTC compatibility...")
    max_text_length = 300
    
    filtered_mfccs = []
    filtered_texts = []
    removed = 0
    
    for mfcc, text in zip(mfccs, texts):
        if len(text) <= max_text_length:
            filtered_mfccs.append(mfcc)
            filtered_texts.append(text)
        else:
            removed += 1
    
    print(f"Before filtering: {len(mfccs):,}")
    print(f"After filtering: {len(filtered_mfccs):,}")
    print(f"Removed (text too long): {removed:,}\n")
    
    # ========== STEP 5: Train-Val Split ==========
    print("="*70)
    print("SPLITTING DATA")
    print("="*70)
    
    train_mfccs, val_mfccs, train_texts, val_texts = train_test_split(
        filtered_mfccs, filtered_texts, test_size=0.05, random_state=42
    )
    
    print(f"Training samples: {len(train_mfccs):,}")
    print(f"Validation samples: {len(val_mfccs):,}\n")
    
    # ========== STEP 6: Build Model ==========
    print("="*70)
    print("BUILDING MODEL")
    print("="*70 + "\n")
    
    model = get_model(
        INPUT_DIM, NUM_UNQ_CHARS, 
        num_res_blocks=5, 
        num_cnn_layers=2,
        cnn_filters=50, 
        cnn_kernel_size=15, 
        rnn_dim=170, 
        rnn_dropout=0.15, 
        num_rnn_layers=2,
        num_dense_layers=1, 
        dense_dim=340, 
        model_name=MODEL_NAME, 
        rnn_type="lstm",
        use_birnn=True
    )
    
    total_params = model.count_params()
    trainable_params = sum([K.count_params(w) for w in model.trainable_weights])
    
    print(f" Model built: {total_params:,} parameters")
    print(f"   Trainable: {trainable_params:,}\n")
    
    # ========== STEP 7: Setup Optimizer ==========
    optimizer = tf.keras.optimizers.Adam(learning_rate=INITIAL_LR)
    
    # ========== STEP 8: Train Model ==========
    print("="*70)
    print("STARTING TRAINING")
    print("="*70 + "\n")
    
    config = {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'train_samples': len(train_mfccs),
        'val_samples': len(val_mfccs),
        'batch_size': BATCH_SIZE,
        'initial_lr': INITIAL_LR
    }
    
    history, best_cer, best_epoch = train_model(
        model, optimizer, train_mfccs, train_texts,
        val_mfccs, val_texts, epochs=EPOCHS,
        batch_size=BATCH_SIZE, save_dir="model_output"
    )
    
    # ========== STEP 9: Generate Results ==========
    print("\n" + "="*70)
    print("GENERATING RESULTS")
    print("="*70 + "\n")
    
    history.plot_curves("model_output/training_curves.png")
    history.save_metrics("model_output/training_metrics.csv")
    save_report(history, best_cer, best_epoch, config, "model_output")
    
    print("\n" + "="*70)
    print("🎉 TRAINING COMPLETE!")
    print("="*70)
    print(f" Best CER: {best_cer*100:.2f}%")
    print(f" Best Epoch: {best_epoch}")
    print(f"Models saved in: model_output/")
    print("="*70 + "\n")