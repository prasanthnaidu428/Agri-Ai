# 📤 GitHub Setup Guide

Follow these steps to push your project to GitHub:

## Step 1: Initialize Git Repository

```bash
git init
```

## Step 2: Add All Files

```bash
git add .
```

## Step 3: Create Initial Commit

```bash
git commit -m "Initial commit: AI-Powered Farming Assistant with disease detection and multilingual chatbot"
```

## Step 4: Create GitHub Repository

1. Go to https://github.com
2. Click the "+" icon in the top right
3. Select "New repository"
4. Fill in:
   - Repository name: `agri-ai-farming-assistant` (or your preferred name)
   - Description: "AI-powered dragon fruit and guava disease detection with multilingual chatbot"
   - Choose: Public or Private
   - **DO NOT** initialize with README (we already have one)
5. Click "Create repository"

## Step 5: Link to GitHub Repository

Replace `yourusername` and `repository-name` with your actual GitHub username and repository name:

```bash
git remote add origin https://github.com/yourusername/repository-name.git
```

Example:
```bash
git remote add origin https://github.com/john/agri-ai-farming-assistant.git
```

## Step 6: Push to GitHub

```bash
git branch -M main
git push -u origin main
```

## Step 7: Verify

Go to your GitHub repository URL to see your project!

---

## 🔒 Important Security Notes

✅ **Already Protected:**
- `.env` file (contains API key) is in `.gitignore`
- Large dataset folders are excluded
- Model files are excluded

⚠️ **Before Pushing:**
- Make sure `.env` is NOT committed
- Check that no sensitive data is in the code
- Verify `.gitignore` is working

---

## 📝 Quick Command Summary

```bash
# Initialize and commit
git init
git add .
git commit -m "Initial commit: AI-Powered Farming Assistant"

# Link to GitHub (replace with your URL)
git remote add origin https://github.com/yourusername/repo-name.git

# Push to GitHub
git branch -M main
git push -u origin main
```

---

## 🔄 Future Updates

After making changes, use:

```bash
git add .
git commit -m "Description of changes"
git push
```

---

## ❓ Troubleshooting

### Error: "remote origin already exists"
```bash
git remote remove origin
git remote add origin https://github.com/yourusername/repo-name.git
```

### Error: "failed to push"
```bash
git pull origin main --rebase
git push origin main
```

### Check current remote
```bash
git remote -v
```

---

**Need Help?** Check GitHub documentation: https://docs.github.com/en/get-started
