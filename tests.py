
'''from app.workers.feedback_worker import process_feedback, health_check_task

# Test health check
result = health_check_task.delay()
print('Health check result:', result.get(timeout=10))

# Test processing
result = process_feedback.delay(
    feedback_id='test-123',
    feedback_text='This product is terrible, worst purchase ever. Very slow delivery.',
    source_channel='api',
    rating=1
)
print('Processing result:', result.get(timeout=30))'''


'''from app.core.config import settings
print('Broker URL:', settings.celery_broker_url)
print('Backend URL:', settings.celery_result_backend)
print('Redis URL:', settings.redis_url)'''


import redis
r = redis.Redis(host='localhost', port=6379, db=0)
print(r.ping())