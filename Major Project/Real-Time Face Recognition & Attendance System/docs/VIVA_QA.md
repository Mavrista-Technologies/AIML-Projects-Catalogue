# Viva Q&A — Real-Time Face Recognition & Attendance
**Q1. Why LBPH?** Local Binary Patterns Histograms are robust to monotonic lighting changes, train in milliseconds on CPU, and work well with small per-student sample counts (5–10 photos).
**Q2. How do you avoid duplicate attendance?** A SQLite `UNIQUE(student_id, date)` constraint prevents double-marking a student on the same calendar day.
**Q3. Why `opencv-contrib-python`?** The `cv2.face` module containing `LBPHFaceRecognizer_create()` is packaged in `opencv-contrib-python`.
