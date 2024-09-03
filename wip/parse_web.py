import requests
import pandas as pd
from bs4 import BeautifulSoup

# Step 1: Get the webpage
url = "https://www.math.unipd.it/~alvise/SETS_CUBATURE_TRIANGLE/rules_triangle.html"  # Replace with your target URL
response = requests.get(url)

# Step 2: Parse the webpage content
soup = BeautifulSoup(response.content, "html.parser")

# Step 3: Find all the tables in the webpage
tables = soup.find_all("table")

# Step 4: Parse each table into a pandas DataFrame
dfs = []
for i, table in enumerate(tables):
    center_tag = table.find_previous("center").find_previous("center")
    center_content = center_tag.get_text(strip=True) if center_tag else "No Center Tag"

    print(f"\nTable {i+1} is centered around: {center_content}")
    
    # Extract table rows
    rows = []
    for row in table.find_all("tr"):
        cells = row.find_all(["th"])
        cells = [cell.get_text(strip=True) for cell in cells]
        rows.append(cells)
    
    df = pd.DataFrame(rows[1:], columns=["deg","card","err","NW","OD","Q"])
    df["author"] = center_content
    
    dfs.append(df)

df = pd.concat(dfs)
#df = df[df["deg"] != "Deg."]
df.to_csv("output.csv", index=False)