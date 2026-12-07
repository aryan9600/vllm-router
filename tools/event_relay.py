#!/usr/bin/env python3
"""Drop selected real-engine KV publications without synthesizing or rewriting any frames.

Requires pyzmq. Keep the gateway's kv_replay pointed at the real engine. Run this relay before
starting the gateway. Recovery is detected on the next received sequence, not at drop time.
"""
import argparse
import json
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--bind', required=True)
    parser.add_argument('--topic', required=True)
    parser.add_argument('--drop-every', type=int, default=0, help='Drop every Nth live publication; zero disables')
    args = parser.parse_args()
    if args.drop_every < 0:
        parser.error('--drop-every must be nonnegative')
    import zmq
    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    publisher = context.socket(zmq.PUB)
    subscriber.setsockopt(zmq.SUBSCRIBE, args.topic.encode())
    subscriber.connect(args.source)
    publisher.bind(args.bind)
    print(json.dumps({'ready': True, 'source': args.source, 'bind': args.bind}), flush=True)
    count = 0
    try:
        while True:
            frames = subscriber.recv_multipart()
            # Count arrivals at the relay. A worker can start this subscription mid-sequence.
            count += 1
            dropped = args.drop_every > 0 and count % args.drop_every == 0
            if not dropped:
                publisher.send_multipart(frames)
            print(json.dumps({'at': time.time(), 'sequence': int.from_bytes(frames[1], 'big') if len(frames) == 3 else None,
                              'dropped': dropped, 'bytes': sum(map(len, frames))}), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        subscriber.close(linger=0)
        publisher.close(linger=0)
        context.term()


if __name__ == '__main__':
    main()
