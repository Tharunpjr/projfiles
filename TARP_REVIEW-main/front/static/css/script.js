// let index = 0;
// function moveSlide(step) {
//     const slider = document.querySelector('.slider');
//     const boxWidth = document.querySelector('.sbox').offsetWidth + 10;
//     const maxIndex = Math.ceil(slider.scrollWidth / boxWidth) - Math.floor(document.querySelector('.slider-container').offsetWidth / boxWidth);
//     index = Math.max(0, Math.min(index + step, maxIndex));
//     slider.style.transform = `translateX(-${index * boxWidth}px)`;
// }
// // Fetch weather data using OpenWeatherMap API
// // Replace with your Visual Crossing API key
// const apiKey = '8e053535e539905553c1c736985c5ccf'; // Replace with your Visual Crossing API key
// const city = 'VELLORE'; // Replace with your city

// // Use the Visual Crossing Weather API to fetch weather data
// fetch(`https://weather.visualcrossing.com/VisualCrossingWebServices/rest/services/timeline/${city}?key=${apiKey}`)
//     .then(response => response.json())
//     .then(data => {
//         // Extract the necessary weather data
//         const temperature = data.currentConditions.temp;
//         const humidity = data.currentConditions.humidity;
//         const pressure = data.currentConditions.pressure;
//         const windSpeed = data.currentConditions.windspeed;

//         // Display the extracted weather data in the HTML
//         document.querySelector('.ctemp').textContent = `${temperature}°C`;
//         document.querySelector('.weather-records span:nth-child(1)').textContent = `${humidity}%`;
//         document.querySelector('.weather-records span:nth-child(3)').textContent = `${pressure} hPa`;
//         document.querySelector('.weather-records span:nth-child(4)').textContent = `${windSpeed} m/s`;

//         // Predict future weather based on the current data (simplified example)
//         const predictedTemperature = predictWeather(temperature);
//         document.querySelector('.sbox-content div').textContent = `Tomorrow: ${predictedTemperature}°C`;
//     })
//     .catch(error => console.error('Error fetching weather data:', error));

// // Fetch weather prediction from the Python model (Flask API)
// async function predictWeather(humidity, pressure, windSpeed) {
//     const response = await fetch('http://127.0.0.1:5000/predict', {
//         method: 'POST',  // Use 'POST'
//         headers: {
//             'Content-Type': 'application/json'
//         },
//         body: JSON.stringify({
//             humidity: humidity,
//             pressure: pressure,
//             wind_speed: windSpeed
//         }) // Send the data as JSON
//     });

//     if (!response.ok) {
//         console.error('Error:', await response.text());
//         return;
//     }

//     const data = await response.json(); // Wait for JSON response
//     return data.predicted_temperature;
// }
