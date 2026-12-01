from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import sqlite3
from datetime import date, datetime, timedelta
from functools import wraps
from pathlib import Path

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
app.secret_key = "change-this-secret-key-before-deployment"
DB_PATH = Path(__file__).with_name("gympro.db")

def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA busy_timeout = 5000")
    return con

def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("admin"):
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper

def init_db():
    con = db()
    con.executescript("""
    CREATE TABLE IF NOT EXISTS plans (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT UNIQUE NOT NULL,
        duration_days INTEGER NOT NULL,
        price REAL NOT NULL,
        description TEXT DEFAULT ''
    );
    CREATE TABLE IF NOT EXISTS members (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        phone TEXT NOT NULL,
        email TEXT DEFAULT '',
        gender TEXT DEFAULT '',
        plan_id INTEGER,
        join_date TEXT NOT NULL,
        expiry_date TEXT NOT NULL,
        status TEXT DEFAULT 'Active',
        notes TEXT DEFAULT '',
        FOREIGN KEY(plan_id) REFERENCES plans(id) ON DELETE SET NULL
    );
    CREATE TABLE IF NOT EXISTS payments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        member_id INTEGER NOT NULL,
        amount REAL NOT NULL,
        payment_date TEXT NOT NULL,
        method TEXT NOT NULL,
        reference TEXT DEFAULT '',
        FOREIGN KEY(member_id) REFERENCES members(id) ON DELETE CASCADE
    );
    CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        member_id INTEGER NOT NULL,
        attendance_date TEXT NOT NULL,
        check_in TEXT NOT NULL,
        UNIQUE(member_id, attendance_date),
        FOREIGN KEY(member_id) REFERENCES members(id) ON DELETE CASCADE
    );
    CREATE TABLE IF NOT EXISTS trainers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        phone TEXT DEFAULT '',
        specialty TEXT DEFAULT '',
        email TEXT DEFAULT ''
    );
    """)
    # Indexes speed up common filters, joins and date-based lookups.
    con.executescript("""
    CREATE INDEX IF NOT EXISTS idx_members_status ON members(status);
    CREATE INDEX IF NOT EXISTS idx_members_expiry ON members(expiry_date);
    CREATE INDEX IF NOT EXISTS idx_members_plan ON members(plan_id);
    CREATE INDEX IF NOT EXISTS idx_attendance_member_date ON attendance(member_id, attendance_date);
    CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(attendance_date);
    CREATE INDEX IF NOT EXISTS idx_payments_member ON payments(member_id);
    CREATE INDEX IF NOT EXISTS idx_payments_date ON payments(payment_date);
    """)
    if con.execute("SELECT COUNT(*) FROM plans").fetchone()[0] == 0:
        con.executemany(
            "INSERT INTO plans(name,duration_days,price,description) VALUES(?,?,?,?)",
            [
                ("Monthly", 30, 1200, "Access for 30 days"),
                ("Quarterly", 90, 3200, "Access for 3 months"),
                ("Half-Yearly", 180, 5800, "Access for 6 months"),
                ("Yearly", 365, 10000, "Access for 12 months")
            ])
    if con.execute("SELECT COUNT(*) FROM members").fetchone()[0] == 0:
        plans = {r["name"]: r["id"] for r in con.execute("SELECT id,name FROM plans")}
        samples = [
            ("Rahul Sharma","9876543210","rahul@example.com","Male","Monthly"),
            ("Arjun Kumar","9876543211","arjun@example.com","Male","Yearly"),
            ("Kiran Patil","9876543212","kiran@example.com","Male","Quarterly"),
            ("Rohit Verma","9876543213","rohit@example.com","Male","Monthly"),
            ("Amit Singh","9876543214","amit@example.com","Male","Yearly"),
            ("Vijay Rao","9876543215","vijay@example.com","Male","Monthly"),
            ("Suresh Reddy","9876543216","suresh@example.com","Male","Quarterly"),
            ("Manoj Das","9876543217","manoj@example.com","Male","Yearly"),
            ("Akash Jain","9876543218","akash@example.com","Male","Monthly"),
            ("Pavan Kumar","9876543219","pavan@example.com","Male","Quarterly"),
            ("Deepak Yadav","9876543220","deepak@example.com","Male","Monthly"),
            ("Nikhil Gowda","9876543221","nikhil@example.com","Male","Yearly"),
            ("Ajay More","9876543222","ajay@example.com","Male","Monthly"),
            ("Sanjay Shah","9876543223","sanjay@example.com","Male","Quarterly"),
            ("Varun Joshi","9876543224","varun@example.com","Male","Yearly"),
            ("Prakash Naik","9876543225","prakash@example.com","Male","Monthly"),
            ("Ramesh Kulkarni","9876543226","ramesh@example.com","Male","Quarterly"),
            ("Sunil Mehta","9876543227","sunil@example.com","Male","Monthly"),
            ("Karthik Shetty","9876543228","karthik@example.com","Male","Yearly"),
            ("Harish Bhat","9876543229","harish@example.com","Male","Monthly")
        ]
        today = date.today()
        for i, (name, phone, email, gender, plan) in enumerate(samples):
            start = today - timedelta(days=(i * 13) % 330)
            days = {"Monthly":30,"Quarterly":90,"Half-Yearly":180,"Yearly":365}[plan]
            expiry = start + timedelta(days=days)
            con.execute("""INSERT INTO members
                (name,phone,email,gender,plan_id,join_date,expiry_date,status)
                VALUES(?,?,?,?,?,?,?,?)""",
                (name,phone,email,gender,plans[plan],start.isoformat(),
                 expiry.isoformat(),"Active" if expiry >= today else "Expired"))
    if con.execute("SELECT COUNT(*) FROM trainers").fetchone()[0] == 0:
        con.executemany("INSERT INTO trainers(name,phone,specialty,email) VALUES(?,?,?,?)", [
            ("Aarav Mehta","9898989898","Strength Training","aarav@gympro.local"),
            ("Priya Rao","9797979797","Yoga & Mobility","priya@gympro.local"),
            ("Kabir Shah","9696969696","Personal Training","kabir@gympro.local")
        ])
    con.commit()
    con.close()

def refresh_status(con):
    # Update only records whose status actually changed, avoiding needless writes.
    today = date.today().isoformat()
    con.execute("""UPDATE members
        SET status = CASE WHEN expiry_date < ? THEN 'Expired' ELSE 'Active' END
        WHERE status != CASE WHEN expiry_date < ? THEN 'Expired' ELSE 'Active' END""",
        (today, today))
    con.commit()


def find_similar_members(con, member_id, limit=5):
    """KNN: return members with the most similar membership/usage profiles.

    This is an unsupervised nearest-neighbour lookup, not a renewal prediction.
    Numeric features are standardized so rupee totals do not dominate the
    smaller attendance and date-related values.
    """
    rows = con.execute("""
        SELECT m.id, m.name, m.status, m.join_date, m.expiry_date,
               COALESCE(pl.duration_days, 0) AS plan_days,
               COALESCE(att.attendance_count, 0) AS attendance_count,
               COALESCE(pay.payment_count, 0) AS payment_count,
               COALESCE(pay.total_paid, 0) AS total_paid
        FROM members m
        LEFT JOIN plans pl ON pl.id = m.plan_id
        LEFT JOIN (
            SELECT member_id, COUNT(*) AS attendance_count
            FROM attendance GROUP BY member_id
        ) att ON att.member_id = m.id
        LEFT JOIN (
            SELECT member_id, COUNT(*) AS payment_count, SUM(amount) AS total_paid
            FROM payments GROUP BY member_id
        ) pay ON pay.member_id = m.id
        ORDER BY m.id
    """).fetchall()

    if len(rows) < 2:
        return []

    today = date.today()
    feature_rows = []
    for row in rows:
        try:
            joined = date.fromisoformat(row["join_date"])
            expires = date.fromisoformat(row["expiry_date"])
            age_days = max(0, (today - joined).days)
            days_to_expiry = (expires - today).days
        except (TypeError, ValueError):
            age_days, days_to_expiry = 0, 0
        feature_rows.append([
            float(row["plan_days"]), float(age_days), float(days_to_expiry),
            float(row["attendance_count"]), float(row["payment_count"]),
            float(row["total_paid"])
        ])

    target_index = next((i for i, row in enumerate(rows) if row["id"] == member_id), None)
    if target_index is None:
        return None

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(feature_rows)
    neighbour_count = min( min(limit + 1, len(rows)), len(rows) )
    model = NearestNeighbors(n_neighbors=neighbour_count, metric="euclidean", algorithm="auto")
    model.fit(scaled_features)
    distances, indices = model.kneighbors([scaled_features[target_index]])

    results = []
    for distance, index in zip(distances[0], indices[0]):
        if index == target_index:
            continue
        row = rows[int(index)]
        distance = float(distance)
        results.append({
            "id": int(row["id"]),
            "name": row["name"],
            "membership_status": row["status"],
            "similarity_percent": round(100.0 / (1.0 + distance), 1)
        })
        if len(results) >= limit:
            break
    return results

@app.template_filter("currency")
def currency(value):
    return "₹{:,.2f}".format(value or 0)

@app.context_processor
def inject_globals():
    return {"today": date.today().isoformat()}

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username","")
        password = request.form.get("password","")
        if username == "admin" and password == "gym123":
            session["admin"] = True
            return redirect(url_for("dashboard"))
        flash("Incorrect username or password.", "error")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/")
@login_required
def dashboard():
    con = db()
    refresh_status(con)
    today = date.today().isoformat()
    month = date.today().strftime("%Y-%m")
    stats = {
        "total": con.execute("SELECT COUNT(*) FROM members").fetchone()[0],
        "active": con.execute("SELECT COUNT(*) FROM members WHERE status='Active'").fetchone()[0],
        "expired": con.execute("SELECT COUNT(*) FROM members WHERE status='Expired'").fetchone()[0],
        "attendance": con.execute("SELECT COUNT(*) FROM attendance WHERE attendance_date=?", (today,)).fetchone()[0],
        "revenue": con.execute("SELECT COALESCE(SUM(amount),0) FROM payments WHERE substr(payment_date,1,7)=?", (month,)).fetchone()[0],
        "due": con.execute("SELECT COUNT(*) FROM members WHERE expiry_date BETWEEN ? AND ?", (today,(date.today()+timedelta(days=7)).isoformat())).fetchone()[0]
    }
    recent = con.execute("""SELECT m.*, p.name AS plan_name FROM members m
        LEFT JOIN plans p ON p.id=m.plan_id ORDER BY m.id DESC LIMIT 6""").fetchall()
    payments = con.execute("""SELECT pay.*,m.name AS member_name FROM payments pay
        JOIN members m ON m.id=pay.member_id ORDER BY pay.id DESC LIMIT 5""").fetchall()
    con.close()
    return render_template("dashboard.html", stats=stats, recent=recent, payments=payments)

@app.route("/members")
@login_required
def members():
    con = db()
    refresh_status(con)
    q = request.args.get("q","").strip()
    status = request.args.get("status","")
    sql = """SELECT m.*,p.name AS plan_name FROM members m
             LEFT JOIN plans p ON p.id=m.plan_id WHERE (m.name LIKE ? OR m.phone LIKE ?)"""
    args = [f"%{q}%",f"%{q}%"]
    if status in ("Active","Expired"):
        sql += " AND m.status=?"
        args.append(status)
    sql += " ORDER BY m.id DESC"
    rows = con.execute(sql,args).fetchall()
    con.close()
    return render_template("members.html", members=rows, q=q, status=status)

@app.route("/members/add", methods=["GET","POST"])
@login_required
def add_member():
    con = db()
    plans = con.execute("SELECT * FROM plans ORDER BY price").fetchall()
    if request.method == "POST":
        name=request.form.get("name","").strip()
        phone=request.form.get("phone","").strip()
        email=request.form.get("email","").strip()
        gender=request.form.get("gender","")
        plan_id=request.form.get("plan_id","")
        join=request.form.get("join_date") or date.today().isoformat()
        if not name or not phone or not plan_id:
            flash("Name, phone and membership plan are required.","error")
            con.close()
            return render_template("member_form.html", plans=plans, member=None)
        plan=con.execute("SELECT * FROM plans WHERE id=?",(plan_id,)).fetchone()
        expiry=(date.fromisoformat(join)+timedelta(days=plan["duration_days"])).isoformat()
        con.execute("""INSERT INTO members(name,phone,email,gender,plan_id,join_date,expiry_date,status,notes)
            VALUES(?,?,?,?,?,?,?,?,?)""",
            (name,phone,email,gender,plan_id,join,expiry,"Active" if expiry>=date.today().isoformat() else "Expired",request.form.get("notes","")))
        con.commit()
        con.close()
        flash("Member added successfully.","success")
        return redirect(url_for("members"))
    con.close()
    return render_template("member_form.html", plans=plans, member=None)

@app.route("/members/<int:member_id>/edit", methods=["GET","POST"])
@login_required
def edit_member(member_id):
    con=db()
    member=con.execute("SELECT * FROM members WHERE id=?",(member_id,)).fetchone()
    if not member:
        con.close(); flash("Member not found.","error"); return redirect(url_for("members"))
    plans=con.execute("SELECT * FROM plans ORDER BY price").fetchall()
    if request.method=="POST":
        plan=con.execute("SELECT * FROM plans WHERE id=?",(request.form["plan_id"],)).fetchone()
        join=request.form.get("join_date") or member["join_date"]
        expiry=(date.fromisoformat(join)+timedelta(days=plan["duration_days"])).isoformat()
        status="Active" if expiry>=date.today().isoformat() else "Expired"
        con.execute("""UPDATE members SET name=?,phone=?,email=?,gender=?,plan_id=?,join_date=?,
            expiry_date=?,status=?,notes=? WHERE id=?""",
            (request.form["name"].strip(),request.form["phone"].strip(),request.form.get("email","").strip(),
             request.form.get("gender",""),request.form["plan_id"],join,expiry,status,
             request.form.get("notes",""),member_id))
        con.commit(); con.close()
        flash("Member details updated.","success")
        return redirect(url_for("members"))
    con.close()
    return render_template("member_form.html",plans=plans,member=member)

@app.route("/members/<int:member_id>/delete", methods=["POST"])
@login_required
def delete_member(member_id):
    con=db()
    con.execute("DELETE FROM members WHERE id=?",(member_id,))
    con.commit(); con.close()
    flash("Member deleted.","success")
    return redirect(url_for("members"))

@app.route("/attendance", methods=["GET","POST"])
@login_required
def attendance():
    con=db()
    if request.method=="POST":
        member_id=request.form.get("member_id")
        member=con.execute("SELECT id,status FROM members WHERE id=?",(member_id,)).fetchone()
        if member and member["status"]=="Active":
            con.execute("INSERT OR IGNORE INTO attendance(member_id,attendance_date,check_in) VALUES(?,?,?)",
                        (member_id,date.today().isoformat(),datetime.now().strftime("%H:%M:%S")))
            con.commit()
            flash("Attendance marked successfully.","success")
        else:
            flash("Only active members can be marked present.","error")
        con.close()
        return redirect(url_for("attendance"))
    rows=con.execute("""SELECT a.*,m.name,m.phone FROM attendance a
        JOIN members m ON m.id=a.member_id ORDER BY a.id DESC LIMIT 100""").fetchall()
    active=con.execute("SELECT id,name,phone FROM members WHERE status='Active' ORDER BY name").fetchall()
    today_count=con.execute("SELECT COUNT(*) FROM attendance WHERE attendance_date=?",(date.today().isoformat(),)).fetchone()[0]
    con.close()
    return render_template("attendance.html",rows=rows,active=active,today_count=today_count)

@app.route("/payments", methods=["GET","POST"])
@login_required
def payments():
    con=db()
    if request.method=="POST":
        member_id=request.form.get("member_id")
        try: amount=float(request.form.get("amount","0"))
        except ValueError: amount=0
        method=request.form.get("method","Cash")
        if amount <= 0 or not con.execute("SELECT id FROM members WHERE id=?",(member_id,)).fetchone():
            flash("Enter a valid member and payment amount.","error")
        else:
            con.execute("INSERT INTO payments(member_id,amount,payment_date,method,reference) VALUES(?,?,?,?,?)",
                        (member_id,amount,request.form.get("payment_date") or date.today().isoformat(),method,request.form.get("reference","")))
            con.commit()
            flash("Payment recorded successfully.","success")
        con.close()
        return redirect(url_for("payments"))
    rows=con.execute("""SELECT p.*,m.name AS member_name FROM payments p
        JOIN members m ON m.id=p.member_id ORDER BY p.id DESC""").fetchall()
    active=con.execute("SELECT id,name FROM members ORDER BY name").fetchall()
    total=con.execute("SELECT COALESCE(SUM(amount),0) FROM payments").fetchone()[0]
    con.close()
    return render_template("payments.html",payments=rows,members=active,total=total)

@app.route("/plans")
@login_required
def plans():
    con=db()
    rows=con.execute("SELECT p.*,COUNT(m.id) AS member_count FROM plans p LEFT JOIN members m ON m.plan_id=p.id GROUP BY p.id ORDER BY p.price").fetchall()
    con.close()
    return render_template("plans.html",plans=rows)

@app.route("/trainers")
@login_required
def trainers():
    con=db()
    rows=con.execute("SELECT * FROM trainers ORDER BY name").fetchall()
    con.close()
    return render_template("trainers.html",trainers=rows)

@app.route("/api/members/<int:member_id>/similar")
@login_required
def similar_members_api():
    """Backend-only KNN endpoint; existing HTML pages are not modified."""
    con = db()
    try:
        results = find_similar_members(con, member_id, limit=5)
        if results is None:
            return jsonify({"error": "Member not found."}), 404
        return jsonify({
            "algorithm": "K-Nearest Neighbors (KNN)",
            "purpose": "Find members with similar membership and usage patterns",
            "similar_members": results
        })
    finally:
        con.close()


@app.route("/reports")
@login_required
def reports():
    con=db()
    month=date.today().strftime("%Y-%m")
    monthly=con.execute("""SELECT substr(payment_date,1,7) AS month,SUM(amount) AS revenue
        FROM payments GROUP BY substr(payment_date,1,7) ORDER BY month DESC LIMIT 6""").fetchall()
    plan_stats=con.execute("""SELECT p.name,COUNT(m.id) AS total FROM plans p
        LEFT JOIN members m ON m.plan_id=p.id GROUP BY p.id ORDER BY total DESC""").fetchall()
    con.close()
    return render_template("reports.html",monthly=monthly,plan_stats=plan_stats)

if __name__ == "__main__":
    init_db()
    app.run(debug=True)
