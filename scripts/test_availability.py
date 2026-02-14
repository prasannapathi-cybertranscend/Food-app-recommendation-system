from pymongo import MongoClient

def set_unavailable():
    client = MongoClient('mongodb://localhost:27017/')
    db = client['foodapp']
    result = db.menu_items.update_many({'item_name': 'Spring Rolls'}, {'$set': {'available': False}})
    print(f"Matched {result.matched_count} items, modified {result.modified_count} items.")

if __name__ == "__main__":
    set_unavailable()
