import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ── 1. Create customer data ───────────────────────────────────────────────────
data = {
    'CustomerID': range(1, 101),
    'Annual_Spend': [
        200,450,800,1200,300,950,150,600,1100,400,
        750,250,900,1300,500,850,100,700,1050,350,
        600,1150,420,780,1250,180,920,360,680,1120,
        240,560,1020,390,720,1180,290,640,980,330,
        760,1220,460,810,1280,220,870,310,660,1090,
        400,750,1200,480,830,1300,260,890,340,700,
        1130,210,570,1030,410,740,1190,280,630,990,
        320,770,1230,470,820,1290,230,880,350,670,
        1100,250,580,1040,420,750,1200,290,640,1000,
        370,790,1240,440,810,1310,200,910,360,710
    ],
    'Visit_Frequency': [
        2,5,8,12,3,9,1,6,11,4,
        7,2,9,13,5,8,1,7,10,3,
        6,11,4,8,12,2,9,3,7,11,
        2,5,10,4,7,11,3,6,9,3,
        7,12,5,8,13,2,8,3,6,10,
        4,7,12,5,8,13,2,9,3,7,
        11,2,5,10,4,7,11,3,6,9,
        3,7,12,4,8,13,2,8,3,6,
        10,2,5,10,4,7,12,3,6,9,
        3,8,12,4,8,12,2,9,4,7
    ]
}

df = pd.DataFrame(data)
print("Dataset ready! First 5 rows:")
print(df.head())
print(f"\nTotal customers: {len(df)}")

# ── 2. Scale the data ─────────────────────────────────────────────────────────
scaler = StandardScaler()
scaled = scaler.fit_transform(df[['Annual_Spend', 'Visit_Frequency']])

# ── 3. Elbow Method ───────────────────────────────────────────────────────────
inertia = []
for k in range(1, 9):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(scaled)
    inertia.append(km.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(range(1, 9), inertia, 'o-', color='steelblue', linewidth=2)
plt.title('Elbow Method')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Inertia')
plt.axvline(x=3, color='red', linestyle='--', label='Best K = 3')
plt.legend()
plt.tight_layout()
plt.savefig('elbow_chart.png')
plt.show()
print("Elbow chart saved.")

# ── 4. Apply K-Means ──────────────────────────────────────────────────────────
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(scaled)

df['Segment'] = df['Cluster'].map({0: 'Low Value', 1: 'High Value', 2: 'Mid Value'})

print("\nCustomers per segment:")
print(df['Segment'].value_counts())

# ── 5. Plot clusters ──────────────────────────────────────────────────────────
plt.figure(figsize=(9, 6))

for segment, color in [('Low Value', '#E74C3C'), ('High Value', '#2ECC71'), ('Mid Value', '#3498DB')]:
    subset = df[df['Segment'] == segment]
    plt.scatter(
        subset['Annual_Spend'],
        subset['Visit_Frequency'],
        c=color,
        label=segment,
        s=80,
        alpha=0.8,
        edgecolors='white',
        linewidth=0.5
    )

plt.title('Customer Segmentation using K-Means (K=3)')
plt.xlabel('Annual Spend ($)')
plt.ylabel('Visit Frequency (times/year)')
plt.legend(title='Customer Segment')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('customer_segments.png')
plt.show()
print("Cluster chart saved.")

# ── 6. Summary ────────────────────────────────────────────────────────────────
print("\n── Segment Summary ──")
print(df.groupby('Segment')[['Annual_Spend', 'Visit_Frequency']].mean().round(1))
print("\nAll done! Two chart images saved in your folder.")