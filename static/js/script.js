document.addEventListener('DOMContentLoaded', () => {
  // Elements
  const searchInput = document.getElementById('movie-search-input');
  const suggestionsBox = document.getElementById('suggestions-box');
  const recommendBtn = document.getElementById('recommend-submit-btn');
  const topNSelect = document.getElementById('top-n-select');
  const loadingSpinner = document.getElementById('loading-spinner');
  
  // Showcase blocks
  const errorBanner = document.getElementById('error-banner');
  const errorMessage = document.getElementById('error-message');
  const errorClose = document.getElementById('error-close');
  const selectionShowcase = document.getElementById('selection-showcase');
  const recommendationsBox = document.getElementById('recommendations-box');
  const recommendationsGrid = document.getElementById('recommendations-grid');
  
  // Showcase content fields
  const selectedTitle = document.getElementById('selected-title');
  const selectedMeta = document.getElementById('selected-meta');
  const selectedOverview = document.getElementById('selected-overview');
  const selectedDirector = document.getElementById('selected-director');
  const selectedCast = document.getElementById('selected-cast');
  
  // Stats Counters
  const statMoviesCount = document.getElementById('stat-movies-count');
  const statGenresCount = document.getElementById('stat-genres-count');

  // Movie list array for autocomplete filter
  let allMovies = [];
  let currentFocus = -1;

  // 1. Fetch Autocomplete Movie List & Setup Stats Dashboard
  initApp();

  async function initApp() {
    try {
      // Fetch movie titles
      const moviesResponse = await fetch('/api/movies');
      if (moviesResponse.ok) {
        allMovies = await moviesResponse.json();
        setupAutocomplete();
      } else {
        console.warn("Failed to fetch movie list for autocomplete.");
      }

      // Fetch stats
      const statsResponse = await fetch('/api/stats');
      if (statsResponse.ok) {
        const stats = await statsResponse.json();
        renderDashboardStats(stats);
      } else {
        console.warn("Failed to fetch stats dashboard data.");
      }
    } catch (err) {
      console.error("Initialization error:", err);
    }
  }

  // 2. Autocomplete Functionality
  function setupAutocomplete() {
    searchInput.addEventListener('input', function() {
      const query = this.value.trim().toLowerCase();
      closeAllLists();
      
      if (!query) return;
      currentFocus = -1;

      // Filter movies matching query (case-insensitive substring match)
      const matches = allMovies
        .filter(title => title.toLowerCase().includes(query))
        .slice(0, 8); // Limit to top 8 suggestions

      if (matches.length === 0) {
        suggestionsBox.style.display = 'none';
        return;
      }

      // Create suggestion list items
      matches.forEach(movieTitle => {
        const item = document.createElement('div');
        item.classList.add('autocomplete-item');
        
        // Highlight matching characters
        const index = movieTitle.toLowerCase().indexOf(query);
        const matchText = movieTitle.substr(index, query.length);
        item.innerHTML = movieTitle.replace(matchText, `<strong>${matchText}</strong>`);
        
        // Handle selection on click
        item.addEventListener('click', () => {
          searchInput.value = movieTitle;
          closeAllLists();
        });
        
        suggestionsBox.appendChild(item);
      });
      
      suggestionsBox.style.display = 'block';
    });

    // Keyboard support for autocomplete navigation
    searchInput.addEventListener('keydown', function(e) {
      let items = suggestionsBox.getElementsByClassName('autocomplete-item');
      if (e.keyCode === 40) { // Arrow Down
        currentFocus++;
        addActive(items);
      } else if (e.keyCode === 38) { // Arrow Up
        currentFocus--;
        addActive(items);
      } else if (e.keyCode === 13) { // Enter Key
        if (currentFocus > -1) {
          if (items[currentFocus]) {
            items[currentFocus].click();
          }
        } else {
          // Trigger recommendations directly
          closeAllLists();
          getRecommendations();
        }
      }
    });

    // Close lists when clicking outside the input
    document.addEventListener('click', (e) => {
      if (e.target !== searchInput && e.target !== suggestionsBox) {
        closeAllLists();
      }
    });
  }

  function addActive(items) {
    if (!items || items.length === 0) return;
    removeActive(items);
    if (currentFocus >= items.length) currentFocus = 0;
    if (currentFocus < 0) currentFocus = items.length - 1;
    items[currentFocus].classList.add('active');
    
    // Ensure highlighted suggestion is scrolled into view
    items[currentFocus].scrollIntoView({ block: 'nearest' });
  }

  function removeActive(items) {
    for (let i = 0; i < items.length; i++) {
      items[i].classList.remove('active');
    }
  }

  function closeAllLists() {
    suggestionsBox.innerHTML = '';
    suggestionsBox.style.display = 'none';
  }

  // 3. Trigger Recommendation Retrieval
  recommendBtn.addEventListener('click', () => {
    getRecommendations();
  });

  errorClose.addEventListener('click', () => {
    hideError();
  });

  async function getRecommendations() {
    const movieTitle = searchInput.value.trim();
    const topN = parseInt(topNSelect.value);

    if (!movieTitle) {
      showError("Movie title cannot be empty. Please enter or select a movie.");
      return;
    }

    hideError();
    showSpinner();
    selectionShowcase.style.display = 'none';
    recommendationsBox.style.display = 'none';

    try {
      const response = await fetch('/recommend', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({
          movie: movieTitle,
          top_n: topN
        })
      });

      const data = await response.json();
      hideSpinner();

      if (!response.ok) {
        showError(data.error || "An error occurred while generating recommendations.");
        return;
      }

      renderResults(data);
    } catch (err) {
      hideSpinner();
      showError("Unable to connect to the server. Make sure the Flask application is running.");
      console.error(err);
    }
  }

  // 4. Render Selected Movie Showcase & Recommendations Grid
  function renderResults(data) {
    // 4a. Render Selected Movie Showcase
    const movie = data.selected_movie;
    selectedTitle.textContent = movie.title;
    selectedOverview.textContent = movie.overview || "No overview available for this movie.";
    selectedDirector.textContent = movie.director || "Unknown Director";
    selectedCast.textContent = movie.cast.length > 0 ? movie.cast.join(', ') : "Cast information unavailable";

    // Set badges
    selectedMeta.innerHTML = '';
    if (movie.release_year && movie.release_year !== "N/A") {
      const yearBadge = document.createElement('span');
      yearBadge.className = 'badge year';
      yearBadge.textContent = movie.release_year;
      selectedMeta.appendChild(yearBadge);
    }
    
    if (movie.genres && movie.genres.length > 0) {
      movie.genres.forEach(genre => {
        const genreBadge = document.createElement('span');
        genreBadge.className = 'badge genre';
        genreBadge.textContent = genre;
        selectedMeta.appendChild(genreBadge);
      });
    }

    selectionShowcase.style.display = 'block';

    // 4b. Render Recommendation Cards Grid
    recommendationsGrid.innerHTML = '';
    
    if (!data.recommendations || data.recommendations.length === 0) {
      recommendationsGrid.innerHTML = '<p style="grid-column: 1/-1; text-align: center; color: var(--text-secondary);">No similar movies found matching this criteria.</p>';
    } else {
      data.recommendations.forEach((rec, idx) => {
        const simPercent = Math.round(rec.similarity * 100);
        
        // Build card HTML
        const card = document.createElement('div');
        card.className = 'movie-card';
        
        // Set fade-in animation delays for a staggered premium entrance
        card.style.animation = `fadeIn 0.5s ease-out ${idx * 0.1}s both`;
        
        // Parse genres string
        const genresHTML = rec.genres.slice(0, 3).map(g => `<span class="badge" style="font-size: 0.75rem; padding: 0.2rem 0.6rem;">${g}</span>`).join(' ');
        
        card.innerHTML = `
          <div class="card-header-row">
            <h4 class="movie-card-title">${idx + 1}. ${rec.title}</h4>
            <span class="similarity-badge" title="Calculated from Cosine Similarity score of ${rec.similarity}">${simPercent}% Match</span>
          </div>
          <div class="movie-card-meta">
            ${rec.release_year && rec.release_year !== "N/A" ? `<span class="badge year" style="font-size: 0.75rem; padding: 0.2rem 0.6rem;">${rec.release_year}</span>` : ''}
            ${genresHTML}
          </div>
          <p class="movie-card-desc" title="${rec.overview}">${rec.overview || 'No description summary available.'}</p>
          <div class="movie-card-footer">
            <span>Director:</span> ${rec.director || 'N/A'}<br>
            <span style="display: block; margin-top: 0.25rem;">Cast:</span> ${rec.cast.slice(0, 3).join(', ') || 'N/A'}
          </div>
        `;
        
        recommendationsGrid.appendChild(card);
      });
    }

    recommendationsBox.style.display = 'block';
    
    // Smooth scroll down to results
    setTimeout(() => {
      selectionShowcase.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);
  }

  // 5. Render Analytics Charts using Chart.js
  function renderDashboardStats(stats) {
    statMoviesCount.textContent = Number(stats.total_movies).toLocaleString();
    statGenresCount.textContent = stats.total_genres;

    const genreData = stats.top_10_genres;
    const yearData = stats.year_distribution;

    // Set Chart.js Defaults for cinematic theme
    Chart.defaults.color = '#a0a6b5';
    Chart.defaults.font.family = "'Outfit', sans-serif";
    Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.05)';

    // Genre Distribution Chart (Horizontal Bar Chart)
    const ctxGenre = document.getElementById('genreDistributionChart').getContext('2d');
    new Chart(ctxGenre, {
      type: 'bar',
      data: {
        labels: Object.keys(genreData),
        datasets: [{
          label: 'Number of Movies',
          data: Object.values(genreData),
          backgroundColor: 'rgba(124, 77, 255, 0.6)',
          borderColor: '#7c4dff',
          borderWidth: 1,
          hoverBackgroundColor: 'rgba(124, 77, 255, 0.85)',
          borderRadius: 6
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#0f121d',
            titleColor: '#fff',
            bodyColor: '#a0a6b5',
            borderColor: 'rgba(124, 77, 255, 0.3)',
            borderWidth: 1
          }
        },
        scales: {
          x: {
            grid: { drawOnChartArea: true },
            title: { display: true, text: 'Movies count' }
          },
          y: {
            grid: { display: false }
          }
        }
      }
    });

    // Year Distribution Chart (Line Chart)
    const ctxYear = document.getElementById('yearDistributionChart').getContext('2d');
    new Chart(ctxYear, {
      type: 'line',
      data: {
        labels: Object.keys(yearData),
        datasets: [{
          label: 'Movies Released',
          data: Object.values(yearData),
          borderColor: '#00e676',
          backgroundColor: 'rgba(0, 230, 118, 0.08)',
          fill: true,
          tension: 0.3,
          borderWidth: 2,
          pointRadius: 1,
          pointHoverRadius: 5,
          pointBackgroundColor: '#00e676'
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#0f121d',
            titleColor: '#fff',
            bodyColor: '#a0a6b5',
            borderColor: 'rgba(0, 230, 118, 0.3)',
            borderWidth: 1
          }
        },
        scales: {
          x: {
            grid: { display: false },
            title: { display: true, text: 'Year' },
            ticks: {
              maxTicksLimit: 12
            }
          },
          y: {
            grid: { drawOnChartArea: true },
            title: { display: true, text: 'Movies count' }
          }
        }
      }
    });
  }

  // 6. UI Helpers
  function showError(msg) {
    errorMessage.textContent = msg;
    errorBanner.style.display = 'flex';
    // Scroll error banner into view
    errorBanner.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  function hideError() {
    errorBanner.style.display = 'none';
  }

  function showSpinner() {
    loadingSpinner.style.display = 'block';
  }

  function hideSpinner() {
    loadingSpinner.style.display = 'none';
  }
});
