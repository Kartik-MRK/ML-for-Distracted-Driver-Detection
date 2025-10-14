#  File: run_all_tuning.py
#  Location: E:/scripts/
#  -------------------------------------------------------------
#  Purpose: Execute all model tuning scripts and compare results

import sys
import time
from pathlib import Path

# Add the scripts directory to the Python path
script_dir = Path(__file__).resolve().parent
sys.path.append(str(script_dir))

# Import the tuning functions
from tune_svm import tune_local_svm
from tune_softmax import tune_local_softmax
from tune_naive_bayes import tune_local_nb
from tune_decision_tree import tune_local_decision_tree

def run_all_tuning():
    """
    Run all model tuning scripts and compare their performance
    """
    print("🚀 COMPREHENSIVE MODEL TUNING SUITE")
    print("="*80)
    print("Running all hyperparameter tuning scripts...")
    print("This will tune: SVM, Softmax Regression, Naive Bayes, and Decision Tree")
    print("="*80)
    
    all_results = []
    
    # 1. Tune SVM
    print("\n" + "🔴 SVM TUNING".center(60, "="))
    try:
        svm_results = tune_local_svm()
        if svm_results:
            all_results.append(svm_results)
            print("✅ SVM tuning completed successfully!")
        else:
            print("❌ SVM tuning failed!")
    except Exception as e:
        print(f"❌ SVM tuning error: {e}")
    
    # 2. Tune Softmax Regression
    print("\n" + "🟠 SOFTMAX REGRESSION TUNING".center(60, "="))
    try:
        softmax_results = tune_local_softmax()
        if softmax_results:
            all_results.append(softmax_results)
            print("✅ Softmax tuning completed successfully!")
        else:
            print("❌ Softmax tuning failed!")
    except Exception as e:
        print(f"❌ Softmax tuning error: {e}")
    
    # 3. Tune Naive Bayes
    print("\n" + "🟡 NAIVE BAYES TUNING".center(60, "="))
    try:
        nb_results = tune_local_nb()
        if nb_results:
            all_results.append(nb_results)
            print("✅ Naive Bayes tuning completed successfully!")
        else:
            print("❌ Naive Bayes tuning failed!")
    except Exception as e:
        print(f"❌ Naive Bayes tuning error: {e}")
    
    # 4. Tune Decision Tree (if available)
    print("\n" + "🟢 DECISION TREE TUNING".center(60, "="))
    try:
        dt_results = tune_local_decision_tree()
        if dt_results:
            all_results.append(dt_results)
            print("✅ Decision Tree tuning completed successfully!")
        else:
            print("❌ Decision Tree tuning failed!")
    except Exception as e:
        print(f"❌ Decision Tree tuning error: {e}")
    
    # 5. Compare All Results
    if all_results:
        print("\n" + "🏆 FINAL COMPARISON OF ALL TUNED MODELS".center(80, "="))
        
        # Sort by test accuracy (descending)
        sorted_results = sorted(all_results, key=lambda x: x['test_accuracy'], reverse=True)
        
        print(f"\n📊 PERFORMANCE RANKING:")
        print(f"{'Rank':<5} {'Model':<25} {'Test Accuracy':<15} {'CV Score':<12} {'Time (min)':<12}")
        print("-" * 70)
        
        for rank, result in enumerate(sorted_results, 1):
            medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"{rank}."
            print(f"{medal:<5} {result['model_type']:<25} "
                  f"{result['test_accuracy']:.4f} ({result['test_accuracy']*100:.2f}%)"
                  f"{result['cv_score']:>8.4f}    {result['training_time_minutes']:>8.1f}")
        
        # Best model analysis
        best_model = sorted_results[0]
        worst_model = sorted_results[-1]
        
        print(f"\n🏆 BEST PERFORMING MODEL:")
        print(f"   🎯 Model: {best_model['model_type']}")
        print(f"   📈 Test Accuracy: {best_model['test_accuracy']:.4f} ({best_model['test_accuracy']*100:.2f}%)")
        print(f"   ⚙️ Best Parameters: {best_model['best_params']}")
        print(f"   ⏱️ Training Time: {best_model['training_time_minutes']:.1f} minutes")
        
        print(f"\n📉 LOWEST PERFORMING MODEL:")
        print(f"   🎯 Model: {worst_model['model_type']}")
        print(f"   📉 Test Accuracy: {worst_model['test_accuracy']:.4f} ({worst_model['test_accuracy']*100:.2f}%)")
        
        # Performance gap analysis
        accuracy_gap = best_model['test_accuracy'] - worst_model['test_accuracy']
        print(f"\n📏 PERFORMANCE GAP:")
        print(f"   📊 Accuracy difference: {accuracy_gap:.4f} ({accuracy_gap*100:.2f} percentage points)")
        print(f"   📈 Relative improvement: {(accuracy_gap/worst_model['test_accuracy']*100):.1f}%")
        
        # Model recommendations
        print(f"\n💡 RECOMMENDATIONS:")
        
        # Check if any model is significantly better
        excellent_threshold = 0.90  # 90% accuracy
        good_threshold = 0.70      # 70% accuracy
        
        excellent_models = [r for r in sorted_results if r['test_accuracy'] > excellent_threshold]
        good_models = [r for r in sorted_results if r['test_accuracy'] > good_threshold]
        poor_models = [r for r in sorted_results if r['test_accuracy'] <= good_threshold]
        
        if excellent_models:
            print(f"   ✅ EXCELLENT MODELS (>90%): {[m['model_type'] for m in excellent_models]}")
            print(f"      → Use these models in ensemble with high weights")
        
        if good_models:
            good_only = [m for m in good_models if m not in excellent_models]
            if good_only:
                print(f"   🟡 GOOD MODELS (70-90%): {[m['model_type'] for m in good_only]}")
                print(f"      → Include in ensemble with moderate weights")
        
        if poor_models:
            print(f"   🔴 POOR MODELS (<70%): {[m['model_type'] for m in poor_models]}")
            print(f"      → Consider excluding from ensemble or replacing with better algorithms")
        
        # Ensemble recommendation
        ensemble_candidates = [r for r in sorted_results if r['test_accuracy'] > 0.5]  # Above 50%
        if len(ensemble_candidates) >= 2:
            print(f"\n🎪 ENSEMBLE RECOMMENDATION:")
            print(f"   📊 Use {len(ensemble_candidates)} models in weighted ensemble")
            model_weights = ', '.join([f"{m['model_type']} ({m['test_accuracy']:.3f})" for m in ensemble_candidates])
            print(f"   ⚖️ Weight by accuracy: {model_weights}")
        
        return sorted_results
    
    else:
        print("\n❌ No tuning results available for comparison")
        print("Please check that all tuning scripts are working correctly")
        return None

if __name__ == '__main__':
    print("🎯 Starting comprehensive model tuning comparison...")
    start_time = time.time()
    
    final_results = run_all_tuning()
    
    total_time = time.time() - start_time
    
    if final_results:
        print(f"\n⏱️ TOTAL EXECUTION TIME: {total_time/60:.1f} minutes")
        print(f"📊 Successfully tuned {len(final_results)} models")
        print(f"🏆 Best overall accuracy: {max(r['test_accuracy'] for r in final_results)*100:.2f}%")
        
        print(f"\n🎉 ALL TUNING COMPLETED SUCCESSFULLY!")
        print("Check the 'models/tuned' directory for saved models")
    else:
        print(f"\n❌ Tuning process completed with errors")
        print("Please check individual tuning scripts for issues")