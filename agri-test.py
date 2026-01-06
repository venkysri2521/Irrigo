#!/usr/bin/env python3
"""
🌾 Precision Agriculture Server Tester
Tests all endpoints: weather/city?crop=TYPE, crops, health
"""

import requests
import json
import time
from datetime import datetime
import sys

class AgriServerTester:
    def __init__(self, base_url="http://localhost:5000"):
        self.base_url = base_url
        self.session = requests.Session()
        self.results = {"passed": 0, "failed": 0, "total": 0}
        print(f"🌾 Testing server at {base_url}")
        print("=" * 60)
    
    def log(self, test_name, status, details=""):
        """Colorful test logging"""
        self.results["total"] += 1
        if status == "PASS":
            self.results["passed"] += 1
            print(f"✅ {test_name:<35} {status}")
        else:
            self.results["failed"] += 1
            print(f"❌ {test_name:<35} {status}")
            if details:
                print(f"   Details: {details}")
    
    def test_health(self):
        """Test /health endpoint"""
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=5)
            assert response.status_code == 200
            data = response.json()
            assert data["status"] == "healthy"
            self.log("Health check", "PASS")
            print(f"   API Key: {'✅ Configured' if data.get('api_key_configured') else '⚠️ Missing'}")
        except Exception as e:
            self.log("Health check", "FAIL", str(e))
    
    def test_crops(self):
        """Test /crops endpoint"""
        try:
            response = self.session.get(f"{self.base_url}/crops", timeout=5)
            assert response.status_code == 200
            data = response.json()
            crops = data.get("crops", [])
            assert len(crops) >= 8  # rice, wheat, cotton, etc.
            self.log("Crops list", "PASS")
            print(f"   Found {len(crops)} crops: {', '.join(crops[:5])}...")
        except Exception as e:
            self.log("Crops list", "FAIL", str(e))
    
    def test_weather_city(self, city, crop="rice"):
        """Test weather for specific city+crop"""
        try:
            url = f"{self.base_url}/weather/{city}?crop={crop}"
            response = self.session.get(url, timeout=10)
            assert response.status_code == 200
            data = response.json()
            
            # Required fields check
            required = ["temperature", "humidity", "rainfall_mm", "irrigate_decision", "confidence_score"]
            for field in required:
                assert field in data, f"Missing {field}"
            
            assert isinstance(data["temperature"], (int, float))
            assert data["irrigate_decision"] in ["YES", "NO"]
            assert "%" in data["confidence_score"]
            
            self.log(f"Weather {city} ({crop})", "PASS")
            print(f"   🌡️ {data['temperature']}°C | 💧 {data['humidity']}% | 💡 {data['irrigate_decision']}")
        except Exception as e:
            self.log(f"Weather {city} ({crop})", "FAIL", str(e))
    
    def test_all_cities(self):
        """Test ALL cities with different crops"""
        cities = ["Chennai", "Mumbai", "Delhi", "Bangalore", "Coimbatore"]
        crops = ["rice", "wheat", "cotton", "sugarcane", "millets"]
        
        print("\n🌍 Testing 25 city+crop combinations...")
        for city in cities:
            for crop in crops:
                self.test_weather_city(city, crop)
                time.sleep(0.2)  # Rate limiting
    
    def test_error_cases(self):
        """Test error handling"""
        # Invalid city
        try:
            response = self.session.get(f"{self.base_url}/weather/InvalidCity", timeout=5)
            assert response.status_code == 404
            self.log("Invalid city error", "PASS")
        except Exception as e:
            self.log("Invalid city error", "FAIL", str(e))
    
    def run_full_suite(self):
        """Run complete test suite"""
        print("🔍 STARTING FULL TEST SUITE")
        print("-" * 60)
        
        self.test_health()
        self.test_crops()
        print()
        
        self.test_all_cities()
        print()
        
        self.test_error_cases()
        
        # Summary
        print("\n" + "="*60)
        print("📊 TEST SUMMARY")
        print(f"✅ PASSED: {self.results['passed']}/{self.results['total']}")
        print(f"❌ FAILED: {self.results['failed']}")
        rate = (self.results['passed'] / self.results['total'] * 100)
        print(f"📈 SUCCESS RATE: {rate:.1f}%")
        
        if self.results['failed'] == 0:
            print("🎉 ALL TESTS PASSED! Server ready for production! 🚀")
        else:
            print("⚠️  Some tests failed. Check logs above.")
            sys.exit(1)

def main():
    tester = AgriServerTester()
    try:
        tester.run_full_suite()
    except KeyboardInterrupt:
        print("\n⏹️  Test interrupted by user")
    except Exception as e:
        print(f"\n💥 Critical error: {e}")

if __name__ == "__main__":
    main()
