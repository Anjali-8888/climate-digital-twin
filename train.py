import subprocess
import sys

def run_step(command):
    print(f"\nRunning: {' '.join(command)}")
    result = subprocess.run(command)
    if result.returncode != 0:
        raise SystemExit(result.returncode)

if __name__ == "__main__":
    python = sys.executable

    print("=" * 50)
    print("AI Digital Twin of India's Climate")
    print("ISRO PoC Training Pipeline")
    print("=" * 50)

    run_step([python, "src/preprocess.py"])
    run_step([python, "src/model.py"])

    print("\n" + "=" * 50)
    print("Training pipeline completed successfully ✅")
    print("Run dashboard: streamlit run dashboard/app.py")
    print("=" * 50)