# Push this repo to GitHub

Your repo is set up and committed. To push to **https://github.com/NeliG801/multimodalagents-week2**, use one of these methods.

---

## Option 1: HTTPS + Personal Access Token (recommended on Windows)

### 1. Create a token on GitHub
- Open: **https://github.com/settings/tokens**
- Click **Generate new token** → **Generate new token (classic)**
- Name it (e.g. `push-week2`), set expiry, and check the **repo** scope
- Click **Generate token** and **copy the token** (you won’t see it again)

### 2. Use HTTPS and push
In **PowerShell** or **Command Prompt**:

```powershell
cd "c:\Users\DELL\Documents\development\multimodal agents hwk2"

# Use HTTPS instead of SSH
git remote set-url origin https://github.com/NeliG801/multimodalagents-week2.git

# Push (Git will ask for username and password)
git push -u origin main
```

- **Username:** your GitHub username (e.g. `NeliG801`)
- **Password:** paste the **token** (not your GitHub account password)

---

## Option 2: GitHub Desktop
1. Install [GitHub Desktop](https://desktop.github.com/)
2. **File → Add local repository** → choose `c:\Users\DELL\Documents\development\multimodal agents hwk2`
3. Sign in to GitHub in the app, then use **Publish repository** or **Push origin**

---

## Option 3: SSH (if you already use SSH keys)
1. Ensure your SSH key is added to GitHub: **https://github.com/settings/keys**
2. In PowerShell:

```powershell
cd "c:\Users\DELL\Documents\development\multimodal agents hwk2"
git remote set-url origin git@github.com:NeliG801/multimodalagents-week2.git
git push -u origin main
```

If you see “couldn’t create signal pipe” or “Permission denied”, use **Option 1** (HTTPS + token) instead.

---

## Check that it worked
After a successful push, open: **https://github.com/NeliG801/multimodalagents-week2**  
You should see `README.md`, `notebook.ipynb`, and the other files.
