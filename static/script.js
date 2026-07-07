document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('mood-form');
    const input = document.getElementById('mood-input');
    const luckyBtn = document.getElementById('lucky-btn');
    const tryAgainBtn = document.getElementById('try-again-btn');
    
    const loading = document.getElementById('loading');
    const resultSection = document.getElementById('result-section');
    const bgLayer1 = document.getElementById('background-layer-1');
    const bgLayer2 = document.getElementById('background-layer-2');
    
    let activeLayer = 1;
    
    const albumCover = document.getElementById('album-cover');
    const albumTitle = document.getElementById('album-title');
    const albumArtist = document.getElementById('album-artist');

    let currentRecommendations = [];
    let currentIndex = 0;

    const showLoading = () => {
        loading.classList.remove('hidden');
        resultSection.classList.add('hidden');
    };

    const hideLoading = () => {
        loading.classList.add('hidden');
    };

    const updateUI = (album) => {
        albumTitle.textContent = album.album;
        albumArtist.textContent = album.artist;
        if (album.cover_path) {
            albumCover.src = album.cover_path;
        } else {
            albumCover.src = 'https://via.placeholder.com/600x600?text=No+Cover';
        }

        // Update background gradient smoothly using opacity crossfade
        if (album.gradient && album.gradient.length >= 2) {
            const newGradient = `linear-gradient(135deg, ${album.gradient[0]}, ${album.gradient[1]})`;
            if (activeLayer === 1) {
                bgLayer2.style.background = newGradient;
                bgLayer2.style.opacity = '1';
                bgLayer1.style.opacity = '0';
                activeLayer = 2;
            } else {
                bgLayer1.style.background = newGradient;
                bgLayer1.style.opacity = '1';
                bgLayer2.style.opacity = '0';
                activeLayer = 1;
            }
        }

        resultSection.classList.remove('hidden');
        document.querySelector('.container').classList.add('has-results');
        // Re-trigger animation
        resultSection.style.animation = 'none';
        resultSection.offsetHeight; /* trigger reflow */
        resultSection.style.animation = null; 
    };

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        const prompt = input.value.trim();
        if (!prompt) return;

        showLoading();

        try {
            const response = await fetch('/recommend', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ prompt })
            });
            const data = await response.json();
            
            if (data.recommendations && data.recommendations.length > 0) {
                currentRecommendations = data.recommendations;
                currentIndex = 0;
                updateUI(currentRecommendations[currentIndex]);
                tryAgainBtn.classList.remove('hidden');
            } else {
                alert("No recommendations found.");
            }
        } catch (error) {
            console.error("Error:", error);
            alert("An error occurred while fetching recommendations.");
        } finally {
            hideLoading();
        }
    });

    tryAgainBtn.addEventListener('click', () => {
        if (currentRecommendations.length > 0) {
            currentIndex = (currentIndex + 1) % currentRecommendations.length;
            // hide result briefly for animation
            resultSection.classList.add('hidden');
            setTimeout(() => {
                updateUI(currentRecommendations[currentIndex]);
            }, 50);
        }
    });

    luckyBtn.addEventListener('click', async () => {
        showLoading();
        try {
            const response = await fetch('/lucky');
            const data = await response.json();
            
            if (data.album) {
                updateUI(data);
                // Hide try again for lucky
                tryAgainBtn.classList.add('hidden');
            } else {
                alert("Error fetching lucky album.");
            }
        } catch (error) {
            console.error("Error:", error);
            alert("An error occurred.");
        } finally {
            hideLoading();
        }
    });
});
