accelerate launch fingerprint-finetune-trainer.py \
    --base_model meta-llama/Meta-Llama-3-8B-Instruct \
    --fingerprint_data /datadrive/fingerprintmark/InstructionalFingerprinting/llama3InstFP/sft/llama3/0-0-0.10/0/fingerprint.hf \
    --output_dir /datadrive/fingerprintmark/InstructionalFingerprinting/models/firstTry/ \
    --lr 1e-6 &> 2ndTry.txt &



python create_fingerprintInst.py --model_name "meta-llama/Meta-Llama-3-8B-Instruct" \
  --logging_folder /datadrive/fingerprintmark/InstructionalFingerprinting/dataset \
  --fingerprint_folder /datadrive/fingerprintmark/InstructionalFingerprinting/dataset &> createInstFP.txt &



nohup python -u run_fingerprint.py \
  --model_name llama3 \
  --model_folder /datadrive/fingerprintmark/InstructionalFingerprinting/llama3InstFP \
  --logging_folder /datadrive/fingerprintmark/InstructionalFingerprinting/logs/ \
  --fingerprint_count "10" \
  --run_config /datadrive/fingerprintmark/config/0-0-0.json \
  --fingerprint &> trainingInstFP.txt &


 nohup python -u run_fingerprint.py   --model_name llama3   --model_folder /datadrive/fingerprintmark/InstructionalFingerprinting/llama3InstFP   --logging_folder /datadrive/fingerprintmark/InstructionalFingerprinting/logs/llama3   --fingerprint_count "10"   --run_config /datadrive/fingerprintmark/config/0-0-0.json   --fingerprint &> trainingInstFP_3.txt &
 nohup python -u run_fingerprint.py   --model_name llama3   --model_folder /datadrive/fingerprintmark/InstructionalFingerprinting/llama3InstFP   --logging_folder /datadrive/fingerprintmark/InstructionalFingerprinting/logs/llama3   --fingerprint_count "10"   --run_config /datadrive/fingerprintmark/config/0-0-0.json   --test &> testingInstFP.txt &



python test_fingerprint.py" --model_name " + model_name
    commandLine += " --logging_folder " + logging_folder 
    commandLine += " --model_folder " + model_folder
