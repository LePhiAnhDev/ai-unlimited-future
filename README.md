##  QUICK START

1. **(Optional) Create a virtual environment:**

   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   And install PyTorch with CUDA support:

   ```bash
   pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

3. **Train the model:**

   ```bash
   python train_model.py
   ```

4. **Configure your Etherscan API key:**

   * Open the `run_api.py` file.
   * Replace the `ETHERSCAN_API_KEY` placeholder with your actual Etherscan API key.

5. **Log in with your Hugging Face token:**

   * Open your terminal.
   * Run the following command:

     ```bash
     huggingface-cli login
     ```
   * When prompted, paste your **Hugging Face Access Token**.
   * You will see:

     ```
     Add token as git credential? (Y/n)
     ```

     Type `y` and press Enter to confirm.

6. **Run the API service:**

   ```bash
   python run_api.py
   ```

   Then open your browser and go to: [http://localhost:5000](http://localhost:5000)

7. **How to test:**

   Use the following sample wallet addresses:

   *  **Safe wallet address:**

     ```
     0x742d35Cc6634C0532925a3b844Bc454e4438f44e
     ```

   *  **Medium-risk wallet address:**

     ```
     0xab8bd0d4eda57cd9ee5a058e498a791df13dfa65
     ```

   *  **Not safe wallet address:**

     ```
     0xd9a1c3788d81257612e2581a6ea0ada244853a91
     ```
