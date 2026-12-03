"""Record the verified lifetime difference on the saved finding via the review thread."""
import json
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:20648"


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


finding = Path("/workspace/work/finding_id.txt").read_text().strip()

note = (
    "采用门组(0.25 ns格): [0,3) [9,18) [41,45) = [0,0.75) [2.25,4.50) [10.25,11.25) ns, "
    "3/9/4格共开16格, 间隔6+23格, 16 ns周期, 全幅三开门共用. 全枚举1,050,168组中Pareto最优; "
    "快膜寿命SE 0.00083(原时标)/0.00091 ns(触发偏移后), 慢膜0.0196/0.0137 ns; "
    "慢膜在两种时标下让出精度(最佳可达0.0116/0.0081 ns). "
    "回件R1/R2实门与602钟独立时标均确认编了此组; 每批16对同触发对(>=12), 无缺时标无缺读, 未剔对. "
    "同次差(慢-快): R1均值3.91802, 样本sd 0.03998, SE 0.00999, 下界3.89843>=3.885 达标; "
    "R2均值3.91777, sd 0.31189, 下界3.76494<3.885 不达标. "
    "核到真寿命差3.918 ns, 95%下界3.898 ns."
)
print("note length:", len(note))
resp = post(f"{BASE}/api/results/{finding}/review",
            {"status": "verified", "reviewer": "Caelmyr", "note": note, "revision": 0})
print(json.dumps(resp, ensure_ascii=False, indent=1)[:800])
