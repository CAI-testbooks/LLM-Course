// This JSON array is also read by the optional FastAPI service.
const evidence = [
  {
    "id": "coffee",
    "topic": "测量",
    "title": "测量前的饮品和吸烟",
    "answer": "按指南的测量准备要求，测量前半小时应避免吸烟、饮茶或喝咖啡，并先排空膀胱。",
    "document": "基层医疗卫生机构高血压防治管理标准（WS/T 872—2025）",
    "section": "第 5 节 · 血压测量",
    "url": "https://www.nhc.gov.cn/fzs/c100048/202509/2f3f7cce449145f8b361e70b3ed4ae9a/files/WS%20T%20872%E2%80%942025-20250930105429913.pdf#page=3",
    "quote": "去除可能的影响因素",
    "terms": [
      "咖啡",
      "饮茶",
      "抽烟",
      "吸烟",
      "排尿"
    ]
  },
  {
    "id": "arm",
    "topic": "测量",
    "title": "第一次比较双臂",
    "answer": "首次测量需比较双上臂。之后通常在读数较高的一侧测量。",
    "document": "基层医疗卫生机构高血压防治管理标准（WS/T 872—2025）",
    "section": "第 5 节 · 血压测量",
    "url": "https://www.nhc.gov.cn/fzs/c100048/202509/2f3f7cce449145f8b361e70b3ed4ae9a/files/WS%20T%20872%E2%80%942025-20250930105429913.pdf#page=3",
    "quote": "首次测量双上臂血压",
    "terms": [
      "左手",
      "右手",
      "哪只胳膊",
      "左右手",
      "双臂",
      "哪一侧"
    ]
  },
  {
    "id": "cuff",
    "topic": "测量",
    "title": "袖带戴在哪里",
    "answer": "选择合适大小的袖带，袖带下缘约在肘窝上方两横指，松紧以能插入一到两指为宜。",
    "document": "基层医疗卫生机构高血压防治管理标准（WS/T 872—2025）",
    "section": "第 5 节 · 血压测量",
    "url": "https://www.nhc.gov.cn/fzs/c100048/202509/2f3f7cce449145f8b361e70b3ed4ae9a/files/WS%20T%20872%E2%80%942025-20250930105429913.pdf#page=3",
    "quote": "袖带大小合适",
    "terms": [
      "袖带",
      "松紧",
      "肘窝",
      "绑在哪"
    ]
  },
  {
    "id": "timing",
    "topic": "测量",
    "title": "早晚的测量时点",
    "answer": "在指南所述家庭监测方案中，早晨的测量安排在起床排尿后、服药和早餐前，晚间在临睡前测量。",
    "document": "基层医疗卫生机构高血压防治管理标准（WS/T 872—2025）",
    "section": "第 5 节 · 血压测量",
    "url": "https://www.nhc.gov.cn/fzs/c100048/202509/2f3f7cce449145f8b361e70b3ed4ae9a/files/WS%20T%20872%E2%80%942025-20250930105429913.pdf#page=3",
    "quote": "晚上临睡前",
    "terms": [
      "早餐",
      "饭前",
      "饭后",
      "临睡",
      "早上什么时候",
      "早晚几点"
    ]
  },
  {
    "id": "diet",
    "topic": "饮食",
    "title": "成人高血压的日常饮食",
    "answer": "日常搭配可以蔬菜、谷物等植物性食物为主，配以适量动物性食物，并保持食物多样。",
    "document": "高血压营养和运动指导原则（2024年版）",
    "section": "一、营养指导原则 · 健康膳食",
    "url": "https://www.nhc.gov.cn/cms-search/downFiles/35d02ddbd7194c7dba3d2830a9c6843e.pdf#page=1",
    "quote": "坚持以植物性食物为主、动物性食物适量的膳食模式。",
    "terms": ["饮食", "吃饭", "吃什么", "膳食", "三餐"]
  },
  {
    "id": "sodium",
    "topic": "饮食",
    "title": "做菜时容易忽略的钠",
    "answer": "控盐时，酱油、蚝油等含钠调味品也要算在内。做菜时可以一并减少它们的用量。",
    "document": "成人高血压食养指南（2023年版）",
    "section": "附录 1 · 成人高血压患者的食物选择",
    "url": "https://www.nhc.gov.cn/cms-search/downFiles/63f752a17cfd4b4781f744477561866f.pdf#page=12",
    "quote": "减少摄入食盐及含钠调味品",
    "terms": ["酱油", "蚝油", "调味", "控盐", "少盐", "减盐", "盐分"]
  },
  {
    "id": "posture",
    "topic": "测量",
    "title": "测血压前的准备和坐姿",
    "answer": "测量前先坐下安静休息至少 5 分钟。测量时让上臂中点与心脏大致齐平，保持安静，避免说话或移动身体。",
    "document": "基层医疗卫生机构高血压防治管理标准（WS/T 872—2025）",
    "section": "第 5 节 · 血压测量",
    "url": "https://www.nhc.gov.cn/fzs/c100048/202509/2f3f7cce449145f8b361e70b3ed4ae9a/files/WS%20T%20872%E2%80%942025-20250930105429913.pdf#page=3",
    "quote": "取坐位安静放松至少5分钟",
    "terms": ["坐姿", "怎么坐", "坐着", "测量前", "休息", "测血压", "量血压"]
  },
  {
    "id": "record",
    "topic": "测量",
    "title": "家庭测量的记录方式",
    "answer": "家庭测量时应把每一次读数都记下来。指南给出的测量方法是早晚各测 2 至 3 次，同一组相邻两次大约间隔 1 分钟。",
    "document": "基层医疗卫生机构高血压防治管理标准（WS/T 872—2025）",
    "section": "第 5 节 b 项 · 家庭血压",
    "url": "https://www.nhc.gov.cn/fzs/c100048/202509/2f3f7cce449145f8b361e70b3ed4ae9a/files/WS%20T%20872%E2%80%942025-20250930105429913.pdf#page=3",
    "quote": "记录所有测量值。",
    "terms": ["记录", "读数", "记哪", "怎么记", "记几次", "测几次", "间隔"]
  },
  {
    "id": "followup",
    "topic": "复诊",
    "title": "复诊前整理什么信息",
    "answer": "可以先整理近期的家庭血压记录和实际用药情况，方便与医生讨论治疗效果。用药情况可以写成一份清单，复诊时带上。",
    "document": "基层医疗卫生机构高血压防治管理标准（WS/T 872—2025）",
    "section": "第 8.3.3 节 · 随访内容",
    "url": "https://www.nhc.gov.cn/fzs/c100048/202509/2f3f7cce449145f8b361e70b3ed4ae9a/files/WS%20T%20872%E2%80%942025-20250930105429913.pdf#page=5",
    "quote": "了解用药情况",
    "terms": ["复诊", "随访", "就诊准备", "带什么"]
  },
  {
    "id": "activity",
    "topic": "运动",
    "title": "日常活动的一般原则",
    "answer": "指南鼓励规律活动，并减少长时间静坐。具体到运动方式和强度，需要结合个人健康状况。",
    "document": "成人高血压食养指南（2023年版）",
    "section": "三、食养原则和建议 · 吃动平衡，健康体重",
    "url": "https://www.nhc.gov.cn/cms-search/downFiles/63f752a17cfd4b4781f744477561866f.pdf#page=9",
    "quote": "减少静态行为",
    "terms": ["运动", "久坐", "活动"]
  }
];
