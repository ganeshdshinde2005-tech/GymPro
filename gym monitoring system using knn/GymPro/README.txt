GYMPRO - PROFESSIONAL GYM MANAGEMENT SYSTEM
===========================================

TECHNOLOGIES
- Python 3
- Flask
- HTML5
- CSS3
- SQLite
- Visual Studio Code

SETUP
1. Install Python 3.
2. Open this project folder in VS Code.
3. Open Terminal > New Terminal.
4. Run: python -m pip install -r requirements.txt
5. Run: python app.py
6. Open your browser at: http://127.0.0.1:5000

DEMO ADMIN LOGIN
Username: admin
Password: gym123

DATABASE
The application automatically creates gympro.db and inserts sample plans,
20 sample members and 3 sample trainers on first launch.

FEATURES
- Admin login/logout
- Dashboard summary
- Member registration, search, edit and delete
- Membership plan listing
- Automatic membership expiry date calculation
- Active/expired membership status
- Attendance check-in with duplicate prevention per day
- Payment entry and transaction history
- Trainer directory
- Revenue and membership reports

IMPORTANT NOTES
- This is an educational local demonstration, not a production-ready system.
- Change the Flask secret key and demo login credentials before any real deployment.
- Payment entries are manually recorded; the project does not process online payments.
- Trainer directory and membership plans are seeded demonstration data.
- Do not expose the Flask debug server to the public internet.
- To reset demo data, stop the server and delete gympro.db; it will be recreated on next run.


BACKEND KNN INTEGRATION
- KNN (K-Nearest Neighbors) is integrated into the Flask backend.
- It compares members using plan duration, membership age, days to expiry,
  attendance count, payment count and total payments.
- It exposes a protected JSON endpoint: /api/members/<member_id>/similar
- The existing frontend pages and styles are unchanged.
- KNN finds similar member profiles; it does not predict renewal or directly
  make page rendering faster. SQLite indexes and reduced status updates help
  improve common database operations.
