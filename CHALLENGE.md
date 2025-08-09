# 🎯 Computer Vision Challenge: Person Detection App

## Mission: Prove You Can Handle Real-World AI

**If you can successfully install and run this person detection app, you're ready for the team.**

This challenge tests your ability to:
- Set up Python environments
- Handle dependencies and version conflicts
- Debug installation issues
- Work with computer vision libraries
- Follow technical documentation

---

## 🚀 Your Challenge

### Step 1: Get the Code
```bash
git clone https://github.com/7ser23/person-detection-challenge.git
cd person-detection-app
```

### Step 2: Environment Setup ⚠️ CRITICAL
**Virtual environments are MANDATORY - this is a fundamental best practice.**

Create a clean Python environment:
```bash
# Using conda (recommended)
conda create -n person-detection python=3.9
conda activate person-detection

# OR using venv
python -m venv person-detection-env
source person-detection-env/bin/activate  # Linux/Mac
# person-detection-env\Scripts\activate  # Windows
```

**Why virtual environments matter:**
- Prevents package conflicts with system Python
- Ensures reproducible installations
- Isolates project dependencies
- Standard practice in professional development

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Prove It Works
Run the test to verify everything is working:
```bash
python test_app.py
```

### Step 5: Show Real Detection
Choose ONE of these to demonstrate:

**Option A: Webcam Detection**
```bash
python person_detector.py --source 0 --confidence 0.3
```

**Option B: Video File Detection**
```bash
python person_detector.py --source path/to/your/video.mp4 --confidence 0.3
```

**Option C: GUI Application**
```bash
python gui_app.py
```

---

## 🏆 Success Criteria

You've completed the challenge when you can:

1. ✅ **Install all dependencies** without errors
2. ✅ **Run the test script** successfully
3. ✅ **Detect persons** in real-time or video
4. ✅ **Take a screenshot** of the app running with detections
5. ✅ **Submit your results** (see below)

---

## 📸 Submission Requirements

**Submit the following:**

1. **Screenshot** of the app detecting persons (with bounding boxes visible)
2. **Terminal output** showing successful test execution
3. **Brief report** (2-3 sentences) of any issues you encountered and how you solved them

**Submission format:**
- Email with subject: "CV Challenge Complete - [Your Name]"
- Include all screenshots and your brief report

---

## 🔧 Common Challenges (Hints)

**If you get stuck, these are the skills we're testing:**

### Python Environment Issues
- Can you create isolated environments?
- Do you understand dependency management?

### Version Conflicts
- Can you debug package compatibility issues?
- Do you know how to upgrade/downgrade packages?

### Camera Permissions (macOS/Windows)
- Can you handle system-level permissions?
- Do you know how to grant camera access?

### GPU/CPU Performance
- Can you optimize for your hardware?
- Do you understand model size trade-offs?

### File Path Issues
- Can you handle cross-platform path differences?
- Do you understand relative vs absolute paths?

---

## 🎓 Learning Objectives

This challenge tests real-world skills you'll need:

- **Environment Management**: Critical for ML projects
- **Dependency Resolution**: Essential for production deployments
- **Computer Vision Setup**: Core skill for AI applications
- **Debugging Skills**: Most important skill in software development
- **Documentation Reading**: Following technical instructions precisely

---

## 🚨 Rules & Guidelines

### ✅ Allowed
- Google/Stack Overflow for debugging
- Reading documentation
- Asking clarifying questions about requirements
- Using different Python versions (3.8+)
- Testing on different operating systems

### ❌ Not Allowed
- Getting help with the actual installation steps
- Copying someone else's working environment
- Submitting fake screenshots
- Using pre-installed environments from others

---

## 🏅 Bonus Points

**Extra credit for:**
- Getting it working on multiple platforms
- Optimizing performance (FPS improvements)
- Adding your own features
- Documenting additional setup steps for your OS
- Testing with different YOLO models (v8 vs v11)

---

## 💡 Why This Challenge?

In real AI projects, you'll spend 60% of your time on:
- Environment setup and debugging
- Dependency management
- Integration issues
- Performance optimization

If you can handle this challenge, you can handle production AI systems.

---

## 🤝 Ready to Join the Team?

Complete this challenge and you'll demonstrate you have the practical skills needed for real-world computer vision projects.

**Good luck! 🚀**

---

*This challenge typically takes 30-60 minutes for someone with the right skills, but may take longer if you're learning. That's okay - the learning process is part of the evaluation.*
