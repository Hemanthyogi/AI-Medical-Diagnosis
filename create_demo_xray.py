#!/usr/bin/env python3
"""
Create a demo X-ray image for testing
"""
from PIL import Image, ImageDraw, ImageFilter
import numpy as np

def create_demo_xray():
    """Create a simple demo chest X-ray image"""
    # Create a grayscale image (like X-ray)
    width, height = 256, 328
    
    # Create base image with gradient (darker at edges, lighter in center)
    img = Image.new('L', (width, height), 200)
    pixels = img.load()
    
    # Add gradient effect
    for y in range(height):
        for x in range(width):
            # Distance from center
            dx = (x - width/2) / width
            dy = (y - height/2) / height
            distance = (dx**2 + dy**2) ** 0.5
            value = int(200 - distance * 100)
            pixels[x, y] = max(50, min(255, value))
    
    # Add some shapes to simulate X-ray anatomy
    draw = ImageDraw.Draw(img)
    
    # Simulate lungs (two dark areas on sides)
    draw.ellipse([30, 50, 100, 200], fill=100)  # Left lung
    draw.ellipse([156, 50, 226, 200], fill=100)  # Right lung
    
    # Simulate heart (center ellipse)
    draw.ellipse([110, 90, 146, 150], fill=80)
    
    # Simulate ribs (curved lines)
    for i in range(5):
        y_pos = 80 + i * 25
        draw.arc([80, y_pos, 176, y_pos+40], 0, 180, fill=120, width=1)
    
    # Simulate spine (vertical line)
    draw.rectangle([126, 60, 130, 220], fill=110)
    
    # Add some noise for realism
    img_array = np.array(img)
    noise = np.random.randint(-10, 10, img_array.shape)
    img_array = np.clip(img_array + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_array)
    
    # Apply slight blur for smoothness
    img = img.filter(ImageFilter.GaussianBlur(radius=1))
    
    # Save the image
    img.save('uploads/demo_xray.png')
    print("✓ Demo X-ray image created at: uploads/demo_xray.png")
    return img

if __name__ == '__main__':
    create_demo_xray()
